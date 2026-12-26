import org.gradle.internal.os.OperatingSystem
import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import org.jetbrains.kotlin.gradle.tasks.KotlinNativeLink

plugins {
    alias(libs.plugins.kotlin.multiplatform)
}

val hostOs: OperatingSystem = OperatingSystem.current()

kotlin {
    jvm {
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_21)
        }
        mainRun {
            mainClass = "cn.enaium.gtcrn.examples.waveform.Main_jvmKt"
        }
    }

    // The browser runs the same UI: SDL3 and Dear ImGui come from their
    // Emscripten modules, the page loop drives one frame at a time, and the
    // Web Audio backend of audio-io-kmp is polled from that loop. Kotlin/Wasm's
    // output is a JS loader plus a .wasm module; sdl-kmp and imgui-kmp publish
    // a wasmJs variant (they have no Kotlin/JS variant).
    wasmJs {
        binaries.executable()
        browser {
            commonWebpackConfig {
                outputFileName = "waveform.js"
            }
        }
    }

    // Native targets every dependency publishes klibs for. SDL3, Dear ImGui,
    // audio-io-kmp and onnxruntime-kmp all ship macOS, Linux x86_64 and Windows
    // klibs, so the same UI source builds into a standalone executable.
    macosArm64 { binaries.executable() }
    macosX64 { binaries.executable() }
    linuxX64 { binaries.executable() }
    mingwX64 { binaries.executable() }

    // Materialize the default hierarchy (nativeMain in particular) before the
    // custom desktop source set is wired to it.
    applyDefaultHierarchyTemplate()

    sourceSets {
        commonMain {
            dependencies {
                implementation(project(":gtcrn-kmp"))

                // Dear ImGui + ImPlot bindings and the SDL3 window/renderer
                // they are driven from; audio-io-kmp captures the PCM.
                implementation(libs.imgui.kmp)
                implementation(libs.sdl.kmp)
                implementation(libs.audio.io.kmp)
                implementation(libs.kotlinx.coroutines.core)
            }
        }

        // The JVM and native entry points share the blocking run loop; the
        // browser has its own requestAnimationFrame loop because
        // onnxruntime-web genuinely suspends and runBlocking is unavailable.
        val desktopMain by creating {
            dependsOn(getByName("commonMain"))
        }
        getByName("jvmMain") { dependsOn(desktopMain) }
        getByName("nativeMain") { dependsOn(desktopMain) }

        getByName("wasmJsMain") {
            dependencies {
                implementation(libs.kotlinx.browser)
                // Emscripten runtimes (SDL3, Dear ImGui), the Web Audio glue
                // and the ONNX Runtime web runtime are npm packages. The copy
                // task below stages the non-bundled files next to the page.
                implementation(npm("@enaium/sdl-kmp", libs.versions.sdl.kmp.get()))
                implementation(npm("@enaium/imgui-kmp", libs.versions.imgui.kmp.get()))
                implementation(npm("@enaium/audio-io-kmp", libs.versions.audio.io.kmp.get()))
                // The embedded GTCRN model is zstd-compressed; the runtime
                // decodes it through this package, initialized by index.html.
                implementation(npm("@enaium/zstd-kmp", libs.versions.zstd.kmp.get()))
            }
        }
    }
}

// ==================== Browser assets ====================
// The Kotlin/Wasm module carries the bindings; SDL3, Dear ImGui and zstd are
// Emscripten modules that the page loads first, and audio-io-kmp's glue installs
// the audioIo_* functions. The npm packages are installed by the JS toolchain;
// the ONNX model itself is compiled into the gtcrn-kmp wasm module.
// The JS plugin's npm workspace layout moves the packages around, so resolve
// the runtime files by name instead of a fixed path. Declaring them as inputs
// makes Gradle re-copy when an npm dependency version changes.
val wasmRuntimeFiles = rootProject.fileTree(rootProject.layout.buildDirectory.dir("wasm")) {
    include("**/node_modules/@enaium/sdl-kmp/sdl_kmp_glue.js")
    include("**/node_modules/@enaium/sdl-kmp/sdl_wasm.js")
    include("**/node_modules/@enaium/sdl-kmp/sdl_wasm.wasm")
    include("**/node_modules/@enaium/imgui-kmp/imgui_kmp_glue.js")
    include("**/node_modules/@enaium/imgui-kmp/imgui_kmp_exports.js")
    include("**/node_modules/@enaium/imgui-kmp/imgui_wasm.js")
    include("**/node_modules/@enaium/imgui-kmp/imgui_wasm.wasm")
    include("**/node_modules/@enaium/audio-io-kmp/audio-io-kmp-web.js")
    include("**/node_modules/@enaium/zstd-kmp/zstd_kmp_glue.js")
    include("**/node_modules/@enaium/zstd-kmp/zstd_wasm.js")
    include("**/node_modules/@enaium/zstd-kmp/zstd_wasm.wasm")
}

val copyWasmAssets by tasks.registering {
    description = "Copies the SDL, imgui, audio and zstd runtimes next to the page."
    dependsOn(":kotlinWasmNpmInstall")
    inputs.files(wasmRuntimeFiles).withPropertyName("runtimeFiles").optional()
    inputs.property("sdlKmpVersion", libs.versions.sdl.kmp)
    inputs.property("imguiKmpVersion", libs.versions.imgui.kmp)
    inputs.property("audioIoKmpVersion", libs.versions.audio.io.kmp)
    inputs.property("zstdKmpVersion", libs.versions.zstd.kmp)
    val output = layout.buildDirectory.dir("generated/wasmResources")
    outputs.dir(output)
    doLast {
        val dir = output.get().asFile
        dir.deleteRecursively()
        dir.mkdirs()
        copy {
            from(wasmRuntimeFiles.files.groupBy { it.name }.map { it.value.first() })
            into(dir)
        }
    }
}

tasks.named<ProcessResources>("wasmJsProcessResources") {
    dependsOn(copyWasmAssets)
    from(copyWasmAssets)
}

// SDL3 has to own the first thread on macOS, otherwise video driver init fails
// with "No available video device". `--enable-native-access` silences the JNI
// warnings on JDK 24+.
tasks.withType<JavaExec>().configureEach {
    if (hostOs.isMacOsX) {
        jvmArgs("--enable-native-access=ALL-UNNAMED", "-XstartOnFirstThread")
    }
}

// Run the linked native executable of the host. Executables for other hosts
// are still built by `assemble`; they simply cannot be run here.
fun registerRunTask(targetName: String) {
    val capitalized = targetName.replaceFirstChar { it.uppercase() }
    val linkTask = tasks.named("linkDebugExecutable$capitalized")
    tasks.register<Exec>("run$capitalized") {
        group = "application"
        description = "Runs the $targetName waveform example."
        dependsOn(linkTask)
        doFirst {
            commandLine((linkTask.get() as KotlinNativeLink).outputFile.get().absolutePath)
        }
    }
}

when {
    hostOs.isMacOsX -> {
        registerRunTask("macosArm64")
        registerRunTask("macosX64")
    }

    hostOs.isLinux -> registerRunTask("linuxX64")
}
