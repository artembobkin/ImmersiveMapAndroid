// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

//! What is done to the finished world before the labels and the pins are
//! drawn over it: the port of the Swift `PostProcessingSystem`. The effects
//! (`effects`: FXAA, the glow, the clouds, the weather) stand behind one
//! trait (`effect::PostProcessingEffect`), and the system makes of them one
//! plan a scene (`PostProcessingFramePlan`).
//!
//! With any effect showing, the world is drawn into a picture of the
//! system's own, the input, in place of the screen's. Effects that rewrite
//! the picture run in their order, each reading the one before. The last
//! writes the frame's target, in the overlay's pass, and the additions
//! are blended over it there. Then come the effects that move (the clouds,
//! the rain), and over them the overlay's own layers.
//!
//! A moving effect is drawn again and again over a world that stands
//! still. So when the host says the scene is at rest (`Cache`), the system
//! keeps what the animation is drawn over, and the overlay's layers are
//! drawn once into a transparent picture. A tick of the animation alone
//! then draws the kept background, the moving effects at their new time,
//! and the kept overlay over them: no tile, no building and no label is
//! drawn again (`PostProcessingFramePlan::draw_output`).
//!
//! The system holds its pictures only while it needs them: none with no
//! effect showing, one between two rewrites, the background and the
//! overlay only for an animation that can be replayed. Every picture of
//! the frame's size it holds is listed in `PlanShape`.
//!
//! The pictures lie turned as the screen's do (`vulkan::turn`). The world
//! and the overlay's layers are turned once, as they are drawn, into
//! whichever picture takes them. The draws that copy a picture already
//! lying turned (the carry, FXAA, the glow's add) turn nothing, and the
//! clouds and the weather, which draw by the camera, are turned as the
//! map's own layers are.

pub mod effect;
pub mod effects;
pub mod pipeline_states;

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use ash::vk;

use crate::settings::PostProcessingSettings;
use crate::vulkan::passes::{FrameOps, FramePass, FramePasses, SceneDepth, SideTargets, Targets};
use crate::vulkan::{Device, Frame, Image, Pass, Turn, VulkanError};
use effect::{PostProcessingAnimation, PostProcessingBuild, PostProcessingDestination, PostProcessingDraw, PostProcessingEffect, PostProcessingEffectPlan, PostProcessingFrame, PostProcessingPass, PostProcessingRewrite, PostProcessingScene, PostProcessingTarget, PostProcessingTick};
use effects::bloom::BloomEffect;
use effects::clouds::CloudEffect;
use effects::fxaa::FxaaEffect;
use effects::weather::WeatherEffect;
use pipeline_states::PostProcessingCarryPipeline;

/// What of a frame may be kept for the ticks of an animation after it. An
/// export or a moving camera takes the direct path through the overlay's
/// pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cache {
    None,
    /// The overlay draws nothing in this frame: the world alone is kept.
    World,
    WorldAndOverlay,
}

/// The pictures of the frame's size a plan holds and whether it can be
/// replayed, by what the effects do in it: the logic of
/// `PostProcessingSystem::plan` with no GPU in it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanShape {
    /// The pictures between the rewrites: none for one rewrite or fewer,
    /// one for two, and two that swap for more.
    pub intermediates: usize,
    /// Whether an effect moves while the world stands still.
    pub is_animated: bool,
    /// Whether the layers above a moving effect are drawn once, on
    /// transparent black, when the scene comes to rest.
    pub overlay: bool,
    /// Whether a tick of the animation alone can draw this scene again.
    pub can_replay: bool,
    /// Whether what the animation is drawn over is kept apart from the
    /// input. Only needed if an animated effect shares a frame with static
    /// effects. Otherwise the input itself is the background of the animation.
    pub background: bool,
}

impl PlanShape {
    /// The shape of a frame with this many rewrites, additions and animations, kept by `cache`.
    pub fn of(rewrites: usize, additions: usize, animations: usize, cache: Cache) -> PlanShape {
        let is_animated = animations > 0;
        let can_replay = is_animated && cache != Cache::None;
        PlanShape {
            intermediates: match rewrites {
                0 | 1 => 0,
                2 => 1,
                _ => 2,
            },
            is_animated,
            overlay: is_animated && cache == Cache::WorldAndOverlay,
            can_replay,
            background: can_replay && (rewrites > 0 || additions > 0),
        }
    }

    /// The pictures of the frame's size the system holds for the plan: the
    /// input, which every plan has, and the ones above.
    pub fn full_size_pictures(&self) -> usize {
        1 + self.intermediates + usize::from(self.background) + usize::from(self.overlay)
    }

    /// What is drawn into the frame's target, in order: by a whole frame,
    /// after its passes, and by every tick of the animation after it.
    pub fn output_steps(&self, rewrites: usize, additions: usize, animations: usize) -> Vec<OutputStep> {
        let mut steps = Vec::new();
        if self.background {
            // The static effects were drawn once, in a pass of their own.
            steps.push(OutputStep::CarryBackground);
        } else {
            steps.extend(self.background_steps(rewrites, additions));
        }
        steps.extend((0..animations).map(OutputStep::Animation));
        if self.overlay {
            steps.push(OutputStep::CarryOverlay);
        }
        steps
    }

    /// What makes the picture the animations are drawn over: the last
    /// rewrite, or the world carried across with none, then the additions.
    pub fn background_steps(&self, rewrites: usize, additions: usize) -> Vec<OutputStep> {
        let mut steps = vec![if rewrites > 0 { OutputStep::LastRewrite } else { OutputStep::CarryWorld }];
        steps.extend((0..additions).map(OutputStep::Addition));
        steps
    }
}

/// One draw into the frame's target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputStep {
    /// The world, or what the rewrites before the last made of it, through the last rewrite.
    LastRewrite,
    /// The world as it is: no effect rewrites it.
    CarryWorld,
    /// An addition blended over the picture, by its place among them.
    Addition(usize),
    /// The kept picture of the three above.
    CarryBackground,
    /// A moving effect at the tick's time, by its place among them.
    Animation(usize),
    /// The kept overlay, over the moving effects.
    CarryOverlay,
}

/// A picture of the system's own, of the frame's size and format, with the
/// targets a pass of the frame's shape draws into it by.
#[derive(Clone)]
struct Picture {
    image: Image,
    targets: Arc<Targets>,
}

/// A picture between two rewrites, drawn in a pass with no depth.
struct Intermediate {
    image: Image,
    targets: Arc<SideTargets>,
}

/// What the system reads of a frame to plan it.
pub struct PostProcessingRequest<'a> {
    pub settings: &'a PostProcessingSettings,
    pub scene: Option<&'a PostProcessingScene>,
    /// The map's size upright, in pixels.
    pub draw_size: (u32, u32),
    pub pixels_per_point: f64,
    pub cache: Cache,
    /// Whether the overlay reads the world's depth in this frame (the road
    /// names behind the buildings): the world's pass then leaves it for
    /// the overlay's, on those frames only.
    pub keeps_scene_depth: bool,
    /// The screen's targets: the size, the turn and the depths the system's pictures share.
    pub targets: &'a Targets,
    pub passes: &'a mut FramePasses,
}

/// The post-processing of one scene: what a whole frame draws, and what a
/// tick of the animation after it draws again. It keeps the pictures and
/// the draws, never the frame they were planned in.
pub struct PostProcessingFramePlan {
    /// The picture the world's pass draws into, and the pass it is drawn in.
    pub input: Arc<Targets>,
    pub world_pass: FramePass,
    /// The system's own passes, between the world's and the overlay's.
    pub passes: Vec<PostProcessingPass>,
    pub shape: PlanShape,
    /// The transparent picture the overlay's layers are drawn into, with
    /// the pass, for an animation that keeps them.
    pub overlay: Option<(Arc<Targets>, FramePass)>,
    /// The size and the format the plan was made for: a target of another is another scene.
    pub size: (u32, u32),
    background: Vec<PostProcessingDraw>,
    animations: Vec<PostProcessingAnimation>,
    overlay_draw: Option<PostProcessingDraw>,
    /// How the map lies turned in the pictures.
    turn: Turn,
}

impl PostProcessingFramePlan {
    pub fn is_animated(&self) -> bool {
        self.shape.is_animated
    }

    pub fn can_replay(&self) -> bool {
        self.shape.can_replay
    }

    /// Records the system's own passes, after the world's pass.
    pub fn record_passes(&self, device: &Device, frame: &Frame) {
        for step in &self.passes {
            match &step.target {
                PostProcessingTarget::Texture { pass, targets } => {
                    let mut pass = Pass::begin_filter(device, frame, pass, targets);
                    (step.draw)(frame, &mut pass);
                }
                PostProcessingTarget::Output { pass, targets } => {
                    let mut pass = Pass::begin(device, frame, pass, targets, 0, [0.0; 4]);
                    pass.begin_overlay();
                    // What it draws lies turned already.
                    pass.set_turn(Turn::None);
                    (step.draw)(frame, &mut pass);
                }
            }
        }
    }

    /// Draws the frame's picture into the overlay's half of the pass onto
    /// its target: the background, the moving effects at `tick`, and the
    /// kept overlay when there is one. The same for a whole frame and for a
    /// tick of the animation after it. It leaves the pass turned as the
    /// map's own layers draw.
    pub fn draw_output(&self, tick: &PostProcessingTick, frame: &Frame, pass: &mut Pass<'_>) {
        pass.set_turn(Turn::None);
        for draw in &self.background {
            draw(frame, pass);
        }
        // By the camera, as the map's layers: turned with the screen.
        pass.set_turn(self.turn);
        for animation in &self.animations {
            animation(tick, frame, pass);
        }
        if let Some(overlay) = &self.overlay_draw {
            pass.set_turn(Turn::None);
            overlay(frame, pass);
            pass.set_turn(self.turn);
        }
    }
}

/// The post-processing: the effects in their order, and the pictures of
/// the frame's size they are chained through.
pub struct PostProcessingSystem {
    device: Arc<Device>,
    format: vk::Format,
    /// The pass into a picture between two rewrites, made by the first plan.
    texture_pass: Option<FramePass>,
    /// Made by the first plan.
    carry: Option<PostProcessingCarryPipeline>,
    effects: Vec<Box<dyn PostProcessingEffect + Send>>,
    /// The cloud draws recorded so far, for the tests.
    cloud_draws: Arc<AtomicU64>,
    /// The finished world. Held only while an effect shows.
    input: Option<Picture>,
    intermediates: Vec<Intermediate>,
    /// What an animation is drawn over, when static effects share its frame.
    background: Option<Picture>,
    /// The layers above a moving effect, drawn once on transparent black when the scene comes to rest.
    overlay: Option<Picture>,
}

impl PostProcessingSystem {
    /// The system of a map whose pictures are of `format`, with the cloud
    /// cover the host ships, if it does (`CloudEffect`).
    pub fn new(device: &Arc<Device>, format: vk::Format, cloud_mask: Option<Arc<[u8]>>) -> PostProcessingSystem {
        let clouds = CloudEffect::new(cloud_mask);
        let cloud_draws = clouds.draws();
        PostProcessingSystem { device: device.clone(), format, texture_pass: None, carry: None, effects: PostProcessingSystem::standard_effects(clouds), cloud_draws, input: None, intermediates: Vec::new(), background: None, overlay: None }
    }

    /// The effects in the order they run. The ones that move come after
    /// the ones that stand, so the background of the animation can be kept.
    fn standard_effects(clouds: CloudEffect) -> Vec<Box<dyn PostProcessingEffect + Send>> {
        vec![Box::new(FxaaEffect::default()), Box::new(BloomEffect::default()), Box::new(clouds), Box::new(WeatherEffect::default())]
    }

    /// Whether any effect runs by `settings`, whatever the camera shows of
    /// it: such a map keeps the world's depth where one pass can leave it
    /// for another (`Targets::new`).
    pub fn wants(&self, settings: &PostProcessingSettings) -> bool {
        settings.is_enabled && self.effects.iter().any(|effect| effect.is_enabled(settings))
    }

    /// The cloud draws recorded so far.
    pub fn cloud_draws(&self) -> u64 {
        self.cloud_draws.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The pictures of the frame's size the system holds now.
    pub fn held_pictures(&self) -> usize {
        usize::from(self.input.is_some()) + self.intermediates.len() + usize::from(self.background.is_some()) + usize::from(self.overlay.is_some())
    }

    /// The post-processing of a frame, or `None` when it is off or shows
    /// nothing at this camera: the world then goes straight into the
    /// target, and the system holds no picture. A plan the device refuses
    /// something for is no plan either.
    pub fn plan(&mut self, request: PostProcessingRequest<'_>) -> Option<PostProcessingFramePlan> {
        match self.planned(request) {
            Ok(plan) => plan,
            Err(error) => {
                log::warn!("the frame goes without its post-processing: {error}");
                self.release_textures();
                None
            }
        }
    }

    fn planned(&mut self, request: PostProcessingRequest<'_>) -> Result<Option<PostProcessingFramePlan>, VulkanError> {
        let settings = request.settings;
        // An effect that is on but hidden at this camera keeps what it holds.
        let mut enabled = Vec::new();
        for (index, effect) in self.effects.iter_mut().enumerate() {
            if !settings.is_enabled || !effect.is_enabled(settings) {
                effect.release_resources();
                continue;
            }
            let visibility = effect.visibility(request.scene);
            if visibility > 0.0 {
                enabled.push((index, visibility));
            }
        }
        if enabled.is_empty() {
            self.release_textures();
            return Ok(None);
        }

        let passes = request.passes;
        // The pipelines are built for any pass of the frame's shape, and for the pass between two rewrites.
        let output = passes.get(FrameOps { clears: false, left_in: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, depth: SceneDepth::InPass })?;
        if self.texture_pass.is_none() {
            self.texture_pass = Some(FramePass::filter(&self.device, "a rewrite's pass", self.format)?);
        }
        let texture_pass = self.texture_pass.clone().expect("made above");
        let build = PostProcessingBuild { device: &self.device, output: &output, texture: &texture_pass };
        if self.carry.is_none() {
            self.carry = Some(PostProcessingCarryPipeline::new(&build)?);
        }
        let input = PostProcessingSystem::picture(&self.device, self.format, &mut self.input, request.targets, &output)?;

        let mut plan_passes = Vec::new();
        let mut rewrites: Vec<PostProcessingRewrite> = Vec::new();
        let mut additions: Vec<PostProcessingDraw> = Vec::new();
        let mut animations: Vec<PostProcessingAnimation> = Vec::new();
        for (index, visibility) in enabled {
            let frame = PostProcessingFrame { build: &build, world: &input.image, draw_size: request.draw_size, pixels_per_point: request.pixels_per_point, settings, scene: request.scene, visibility };
            let effect = &mut self.effects[index];
            let planned = effect.plan(&frame).unwrap_or_else(|error| {
                log::warn!("the frame goes without {}: {error}", effect.name());
                None
            });
            match planned {
                Some(PostProcessingEffectPlan::Rewrite(draw)) => rewrites.push(draw),
                Some(PostProcessingEffectPlan::Addition { passes, draw }) => {
                    plan_passes.extend(passes);
                    additions.push(draw);
                }
                Some(PostProcessingEffectPlan::Animation(draw)) => animations.push(draw),
                None => effect.release_resources(),
            }
        }

        let shape = PlanShape::of(rewrites.len(), additions.len(), animations.len(), request.cache);
        // Every rewrite but the last draws into a picture between two of
        // them, the last writes the frame's target.
        self.intermediates.truncate(shape.intermediates);
        self.intermediates.retain(|intermediate| (intermediate.image.width(), intermediate.image.height()) == (input.image.width(), input.image.height()));
        while self.intermediates.len() < shape.intermediates {
            let image = Image::scene(&self.device, self.format, input.image.width(), input.image.height())?;
            let targets = Arc::new(SideTargets::new(&self.device, &texture_pass, &image)?);
            self.intermediates.push(Intermediate { image, targets });
        }
        let last_rewrite = rewrites.pop();
        let mut source = input.image.clone();
        for (index, rewrite) in rewrites.iter().enumerate() {
            let target = &self.intermediates[index % self.intermediates.len()];
            plan_passes.push(PostProcessingPass { label: "Rewrite", target: PostProcessingTarget::Texture { pass: texture_pass.clone(), targets: target.targets.clone() }, draw: rewrite(&source, PostProcessingDestination::Texture)? });
            source = target.image.clone();
        }

        let carry = self.carry.as_mut().expect("made above");
        let mut carried: Vec<Image> = Vec::new();
        let mut additions = additions.into_iter().map(Some).collect::<Vec<_>>();
        let mut background: Vec<PostProcessingDraw> = Vec::new();
        for step in shape.background_steps(usize::from(last_rewrite.is_some()), additions.len()) {
            match step {
                OutputStep::LastRewrite => background.push(last_rewrite.as_ref().expect("the shape has a rewrite")(&source, PostProcessingDestination::Output)?),
                OutputStep::CarryWorld => {
                    background.push(carry.draw(&source, false)?);
                    carried.push(source.clone());
                }
                OutputStep::Addition(index) => background.extend(additions[index].take()),
                _ => unreachable!("the background is a rewrite or the world, and the additions"),
            }
        }

        // A kept background is drawn once, in a pass of its own, with the
        // pipelines of the output: a tick then carries it across.
        if shape.background {
            let kept = PostProcessingSystem::picture(&self.device, self.format, &mut self.background, request.targets, &output)?;
            let draws = std::mem::take(&mut background);
            plan_passes.push(PostProcessingPass {
                label: "Static effects",
                target: PostProcessingTarget::Output { pass: output.clone(), targets: kept.targets.clone() },
                draw: Box::new(move |frame, pass| {
                    for draw in &draws {
                        draw(frame, pass);
                    }
                }),
            });
            background.push(carry.draw(&kept.image, false)?);
            carried.push(kept.image);
        } else {
            self.background = None;
        }

        let (overlay, overlay_draw) = if shape.overlay {
            let kept = PostProcessingSystem::picture(&self.device, self.format, &mut self.overlay, request.targets, &output)?;
            // The overlay's layers on transparent black, over the world's depth where they read it.
            let depth = if request.keeps_scene_depth { SceneDepth::Loaded } else { SceneDepth::InPass };
            let pass = passes.get(FrameOps { clears: true, left_in: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, depth })?;
            let draw = carry.draw(&kept.image, true)?;
            carried.push(kept.image);
            (Some((kept.targets, pass)), Some(draw))
        } else {
            self.overlay = None;
            (None, None)
        };
        carry.keep(&carried.iter().collect::<Vec<_>>());

        let depth = if request.keeps_scene_depth { SceneDepth::Stored } else { SceneDepth::InPass };
        let world_pass = passes.get(FrameOps { clears: true, left_in: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, depth })?;
        Ok(Some(PostProcessingFramePlan {
            input: input.targets,
            world_pass,
            passes: plan_passes,
            shape,
            overlay,
            size: (request.targets.width, request.targets.height),
            background,
            animations,
            overlay_draw,
            turn: request.targets.turn,
        }))
    }

    /// The picture in `slot` for the screen's targets, made anew when there is none of their size.
    fn picture(device: &Arc<Device>, format: vk::Format, slot: &mut Option<Picture>, screen: &Targets, pass: &FramePass) -> Result<Picture, VulkanError> {
        if let Some(picture) = slot.as_ref().filter(|picture| (picture.image.width(), picture.image.height()) == (screen.width, screen.height) && picture.targets.shares_depths(screen)) {
            return Ok(picture.clone());
        }
        *slot = None;
        let image = Image::scene(device, format, screen.width, screen.height)?;
        let targets = Arc::new(screen.onto(pass, &[image.view()])?);
        Ok(slot.insert(Picture { image, targets }).clone())
    }

    /// Lets go of the pictures of the frame's size: no effect shows, or
    /// the screen's targets were made again and theirs with them.
    pub fn release_textures(&mut self) {
        self.input = None;
        self.intermediates.clear();
        self.background = None;
        self.overlay = None;
        if let Some(carry) = &mut self.carry {
            carry.keep(&[]);
        }
    }

    /// Lets go of everything the system and its effects hold but their
    /// pipelines: the renderer frees its memory, or the app left the screen.
    pub fn release_resources(&mut self) {
        self.release_textures();
        for effect in &mut self.effects {
            effect.release_resources();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use OutputStep::*;

    /// No animation, no cache: FXAA and the glow alone hold the input and nothing else, whatever the host says of the scene.
    #[test]
    fn static_effects_alone_keep_the_input_and_nothing_more() {
        for cache in [Cache::None, Cache::World, Cache::WorldAndOverlay] {
            let fxaa = PlanShape::of(1, 0, 0, cache);
            assert_eq!(fxaa, PlanShape { intermediates: 0, is_animated: false, overlay: false, can_replay: false, background: false });
            assert_eq!(fxaa.full_size_pictures(), 1);
            assert_eq!(fxaa.output_steps(1, 0, 0), [LastRewrite]);
            let both = PlanShape::of(1, 1, 0, cache);
            assert_eq!((both.full_size_pictures(), both.can_replay), (1, false));
            assert_eq!(both.output_steps(1, 1, 0), [LastRewrite, Addition(0)]);
            // The glow alone: the world is carried across, and the glow added.
            assert_eq!(PlanShape::of(0, 1, 0, cache).output_steps(0, 1, 0), [CarryWorld, Addition(0)]);
        }
    }

    /// The pictures between the rewrites: none for one, one for two, two that swap for more.
    #[test]
    fn the_rewrites_are_chained_through_as_few_pictures_as_serve() {
        let between = |rewrites: usize| PlanShape::of(rewrites, 0, 0, Cache::None).intermediates;
        assert_eq!([between(0), between(1), between(2), between(3), between(7)], [0, 0, 1, 2, 2]);
    }

    /// A moving camera or an export takes the direct path: the animation is drawn, and nothing is kept for a tick.
    #[test]
    fn a_scene_that_is_not_kept_cannot_be_replayed() {
        let shape = PlanShape::of(1, 1, 2, Cache::None);
        assert_eq!(shape, PlanShape { intermediates: 0, is_animated: true, overlay: false, can_replay: false, background: false });
        assert_eq!(shape.full_size_pictures(), 1);
        assert_eq!(shape.output_steps(1, 1, 2), [LastRewrite, Addition(0), Animation(0), Animation(1)]);
    }

    /// The clouds alone over a resting globe: the input is their background, and the overlay is kept when it draws anything.
    #[test]
    fn an_animation_alone_is_drawn_over_the_input_itself() {
        let bare = PlanShape::of(0, 0, 1, Cache::World);
        assert_eq!(bare, PlanShape { intermediates: 0, is_animated: true, overlay: false, can_replay: true, background: false });
        assert_eq!(bare.full_size_pictures(), 1);
        assert_eq!(bare.output_steps(0, 0, 1), [CarryWorld, Animation(0)]);
        let labelled = PlanShape::of(0, 0, 1, Cache::WorldAndOverlay);
        assert_eq!(labelled, PlanShape { intermediates: 0, is_animated: true, overlay: true, can_replay: true, background: false });
        assert_eq!(labelled.full_size_pictures(), 2);
        assert_eq!(labelled.output_steps(0, 0, 1), [CarryWorld, Animation(0), CarryOverlay]);
    }

    /// Rain over a smoothed, glowing map at rest: the static effects are drawn once into the background, and a tick draws three things and the animations.
    #[test]
    fn a_cached_tick_draws_the_background_the_animations_and_the_overlay() {
        let shape = PlanShape::of(1, 1, 2, Cache::WorldAndOverlay);
        assert_eq!(shape, PlanShape { intermediates: 0, is_animated: true, overlay: true, can_replay: true, background: true });
        // The input, the background and the overlay.
        assert_eq!(shape.full_size_pictures(), 3);
        assert_eq!(shape.background_steps(1, 1), [LastRewrite, Addition(0)]);
        assert_eq!(shape.output_steps(1, 1, 2), [CarryBackground, Animation(0), Animation(1), CarryOverlay]);
        // Without an overlay to keep, the background alone is.
        let bare = PlanShape::of(1, 0, 1, Cache::World);
        assert_eq!((bare.background, bare.overlay, bare.full_size_pictures()), (true, false, 2));
        assert_eq!(bare.output_steps(1, 0, 1), [CarryBackground, Animation(0)]);
    }
}
