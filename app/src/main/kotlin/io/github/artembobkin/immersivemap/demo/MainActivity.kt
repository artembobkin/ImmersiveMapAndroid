// Copyright (c) 2025-2026 Artem Bobkin.
// SPDX-License-Identifier: MIT

package io.github.artembobkin.immersivemap.demo

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Text
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.sp
import androidx.compose.ui.unit.dp
import io.github.artembobkin.immersivemap.ImmersiveMap
import io.github.artembobkin.immersivemap.ImmersiveMapNotices
import io.github.artembobkin.immersivemap.ImmersiveMapSettings
import io.github.artembobkin.immersivemap.ImmersiveMapStyleFile
import io.github.artembobkin.immersivemap.rememberImmersiveMapState

/**
 * The app the work in progress is run in: the map full screen, with the
 * frame's tile count, the tilt, New York, the globe, night or day, the
 * labels on or off, the edges smooth or not, and the open source notices
 * over it.
 */
class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val map = rememberImmersiveMapState()
            var tiles by remember { mutableIntStateOf(0) }
            var night by remember { mutableStateOf(false) }
            var labels by remember { mutableStateOf(true) }
            var smooth by remember { mutableStateOf(false) }
            var notices by remember { mutableStateOf(false) }
            Box(Modifier.fillMaxSize()) {
                // The map is drawn by a style file, the day's or the night's the library ships,
                // with what the buttons set over it.
                val settings = remember(night, smooth) { ImmersiveMapSettings(if (night) ImmersiveMapStyleFile.night else ImmersiveMapStyleFile.day).msaa(smooth) }
                ImmersiveMap(settings, Modifier.fillMaxSize(), map, onFrame = { tiles = it })
                Row(
                    Modifier
                        .align(Alignment.BottomCenter)
                        .safeDrawingPadding()
                        .padding(16.dp)
                        .background(Color(0xCCFFFFFF), RoundedCornerShape(16.dp))
                        // More buttons than a phone held upright is wide.
                        .horizontalScroll(rememberScrollState())
                        .padding(horizontal = 12.dp, vertical = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("$tiles tiles")
                    FilledTonalButton(onClick = { map.tiltBy(0.15) }) { Text("Tilt") }
                    FilledTonalButton(onClick = { map.tiltBy(-0.15) }) { Text("Level") }
                    FilledTonalButton(onClick = { map.setCameraPosition(40.7128, -74.0060, 14.0, 0.4, 1.0) }) { Text("New York") }
                    FilledTonalButton(onClick = { map.setCameraPosition(48.0, 10.0, 2.0) }) { Text("Globe") }
                    FilledTonalButton(onClick = { night = !night }) { Text(if (night) "Day" else "Night") }
                    FilledTonalButton(onClick = { smooth = !smooth }) { Text(if (smooth) "Sharp" else "Smooth") }
                    FilledTonalButton(onClick = {
                        labels = !labels
                        map.setLabelsEnabled(labels)
                    }) { Text(if (labels) "No labels" else "Labels") }
                    FilledTonalButton(onClick = { notices = true }) { Text("Notices") }
                }
                if (notices) Notices(onClose = { notices = false })
            }
        }
    }
}

/** The library's open source notices, full screen, a line at a time (they are long), closed by the button at the top. */
@androidx.compose.runtime.Composable
private fun Notices(onClose: () -> Unit) {
    val context = LocalContext.current
    val lines = remember { ImmersiveMapNotices.text(context).lines() }
    Box(
        Modifier
            .fillMaxSize()
            .background(Color.White)
            .safeDrawingPadding()
            .padding(16.dp),
    ) {
        LazyColumn(
            Modifier
                .fillMaxSize()
                .padding(top = 56.dp),
        ) {
            items(lines) { line -> Text(line, fontFamily = FontFamily.Monospace, fontSize = 11.sp) }
        }
        FilledTonalButton(onClick = onClose, Modifier.align(Alignment.TopEnd)) { Text("Close") }
    }
}
