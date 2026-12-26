# gtcrn-kmp

![](https://img.cdn1.vip/i/6b0d9fea83a1f_1796055018.webp)

Kotlin Multiplatform streaming speech enhancement with
[GTCRN](https://github.com/Xiaobin-Rong/gtcrn) and
[onnxruntime-kmp](https://github.com/Enaium/onnxruntime-kmp).

GTCRN is an ultra-small speech enhancement model (about 48 K parameters,
33 MMACs/s). This library runs the official streaming ONNX model at its native
16 kHz rate, with the STFT/ISTFT framing, the complex ratio mask and the
convolution/attention/RNN cache plumbing the model needs between hops.

| Target | Notes |
| --- | --- |
| JVM | `com.microsoft.onnxruntime:onnxruntime` via onnxruntime-kmp |
| Android | `onnxruntime-android` AAR via onnxruntime-kmp |
| macOS arm64 / x64 | ONNX Runtime statically embedded in the klib |
| iOS arm64 / x64 / simulator arm64 | ONNX Runtime 1.32.0 statically embedded in the klib; apps must target iOS 15.1+ |
| Linux x64 / arm64 | ONNX Runtime statically embedded in the klib |
| Windows x64 | ONNX Runtime DLL (ship it next to the executable) |
| JS (`js`) | `onnxruntime-web`, so the API is `suspend` |
| Wasm (`wasmJs`) | `onnxruntime-web`, so the API is `suspend` |

The iOS targets are built on onnxruntime-kmp 1.1.0, which embeds the official
iOS static xcframework and its framework link options in the klib; no extra
setup is required beyond targeting iOS 15.1 or newer (the runtime's minimum).

audio-io-kmp publishes no iOS variants, so the SDL+ImGui example targets the
JVM, desktop native and `wasmJs`; iOS apps use `gtcrn-kmp` directly. sdl-kmp and
imgui-kmp publish no Kotlin/JS variant (only `wasmJs` for the browser), so the
example has no `js` target, while `gtcrn-kmp` itself also publishes a `js`
target for callers that provide their own UI.

The library code is pure common Kotlin; only onnxruntime-kmp supplies the
per-platform runtime.

## Dependency

```kotlin
commonMain.dependencies {
    implementation("cn.enaium.gtcrn:gtcrn-kmp:1.0.2")
}
```

## Model

The official streaming model is **embedded in the library artifact** by the
[`cn.enaium.embedresource`](https://github.com/Enaium/embed-resource-kmp) plugin:
`gtcrn-kmp/src/commonMain/resources/gtcrn_simple.onnx` becomes Base64 strings in
the generated `cn.enaium.gtcrn.model.Resources` facade, so `createGtcrn()`
works without a file system, classpath or platform asset lookup on every
target. No model download is needed to use the library.

The file itself comes from the GTCRN repository:

```shell
curl -L -o gtcrn-kmp/src/commonMain/resources/gtcrn_simple.onnx \
  https://github.com/Xiaobin-Rong/gtcrn/raw/main/stream/onnx_models/gtcrn_simple.onnx
```

`gtcrn.onnx` is the same graph before `onnxsim`; either file works. To run a
different model, use `createGtcrn(path)` or `createGtcrn(bytes)`; the embedded
one is only the default.

The model and the GTCRN sources are MIT licensed by Rong Xiaobin; see
`models/LICENSE-GTCRN`. The embedded bytes are zstd-compressed by the plugin
(about 113 KB instead of 535 KB) and decoded on first use through `zstd-kmp`.
JVM, Android and native targets need no setup; on `js`/`wasmJs` the host page
must depend on `@enaium/zstd-kmp` (`1.0.2-fixed.1.6.0`) and initialize it
before the app starts:

```html
<script type="module">
    import { initZstdKmp } from './zstd_kmp_glue.js';

    await initZstdKmp();
    await import('./my-kotlin-app.mjs');
</script>
```

On the JVM, Android and native targets `zstd-kmp` ships its JNI/static runtime
transitively, so only web hosts need that npm package.

The expected interface (validated when the session is created):

| Kind | Name | Shape |
| --- | --- | --- |
| input | `mix` | `[1, 257, 1, 2]` |
| input | `conv_cache` | `[2, 1, 16, 16, 33]` |
| input | `tra_cache` | `[2, 3, 1, 1, 16]` |
| input | `inter_cache` | `[2, 1, 33, 16]` |
| output | `enh` | `[1, 257, 1, 2]` |
| output | `conv_cache_out` | `[2, 1, 16, 16, 33]` |
| output | `tra_cache_out` | `[2, 3, 1, 1, 16]` |
| output | `inter_cache_out` | `[2, 1, 33, 16]` |

## Usage

GTCRN works at 16 kHz mono and runs one inference per 256-sample hop (16 ms).
All model calls are `suspend` because onnxruntime-kmp is asynchronous on the web
targets; on the JVM, Android and native targets they complete without yielding,
so `runBlocking` is fine in an audio loop.

### Live audio: one frame in, one frame out

`GtcrnDenoiser` is the rnnoise-shaped API; it owns the STFT/ISTFT framing and the
model caches, so the caller only deals with 256-sample frames.

```kotlin
import cn.enaium.gtcrn.createGtcrnDenoiser
import kotlinx.coroutines.runBlocking

fun main() = runBlocking {
    val denoiser = createGtcrnDenoiser()   // the embedded official model
    try {
        val input = FloatArray(denoiser.frameSize)   // 256 = 16 ms
        val output = FloatArray(denoiser.frameSize)
        while (streamHasAudio()) {
            readExactly(input)
            denoiser.processFrame(input, output)
            play(output)
        }
        // The last frame is still held back by the 16 ms look-ahead.
        play(denoiser.flush())
    } finally {
        denoiser.close()
    }
}
```

- **The first `processFrame` call produces silence.** That frame is the
  look-ahead; after it, every call returns the denoised previous input frame.
  `denoiser.latencyMillis` is 16 ms.
- `processFrame(input, output)` reuses the caller's buffers and does not
  allocate. `processFrame(input)` allocates and returns a new frame.
- `flush()` returns the final frame, zero-padded to `frameSize`; call it once
  after the last input frame. A denoiser cannot process more frames after that;
  create a new one for the next stream.
- Inputs shorter than `frameSize` are rejected; feed exactly one frame (or at
  least `frameSize` samples).

### Offline

For a whole recording, bypass the frame loop:

```kotlin
val gtcrn = createGtcrn()   // embedded official model
try {
    val enhanced = gtcrn.enhance(pcm16k)   // FloatArray in, same length out
} finally {
    gtcrn.close()
}
```

### Custom models

`createGtcrnDenoiser()` and `createGtcrn()` use the embedded official model.
For another model, pass a path or the model bytes:

```kotlin
val denoiser = createGtcrnDenoiser("custom-gtcrn.onnx")
val denoiser = createGtcrnDenoiser(modelBytes)
```

### Latency

The STFT follows `torch.stft(center=True)` semantics: the first frame needs the
reflection of the first 256 samples, and a time-domain sample is complete once
the next frame starts. The first output block therefore arrives after two hops
(512 samples) of input; from then on the pipeline is 256 samples (16 ms) behind
the input. `Gtcrn.latencySamples` and `Gtcrn.latencyMillis` report that.

The synthesis divides the overlap-add by the window envelope, exactly like
`torch.istft`/`librosa.istft`, so the first and last hops are reconstructed
instead of faded out.

### Advanced: arbitrary chunk sizes

If the audio backend hands back arbitrary sample counts, use the underlying
`Gtcrn` directly instead of forcing reads into 256-sample frames:

```kotlin
val gtcrn = createGtcrn()
val output = FloatArray(count + GTCRN_HOP_SIZE)   // room for one extra hop
val written = gtcrn.process(samples, output, 0, count)
gtcrn.flush(tail)                                  // tail = FloatArray(512)
```

`process` may write one hop more than it was fed when a call ends just past a
frame boundary, which is why the output buffer has one extra hop of room.
`Gtcrn` is also what the bundled waveform example uses to poll the audio device
with a single non-blocking read per UI frame.

### Concurrency

One denoiser (or one `Gtcrn`) owns one ONNX session and one stream of caches. It
is not thread-safe; feed it from one thread at a time. Create one instance per
stream.

## Example

`examples/waveform` is an SDL3 + Dear ImGui + ImPlot application: it captures
16 kHz audio with [audio-io-kmp](https://github.com/Enaium/audio-io-kmp), shows
the raw and the denoised waveforms, reports inference time against the 16 ms
budget, and can play the denoised signal back. It can also mix synthetic
white/pink/brown noise into the capture, so the denoiser has something to
remove in a quiet room.

The same UI runs on the JVM, as a desktop native executable and in the browser.
It does not target iOS because its audio-io-kmp dependency publishes no iOS
variants; use the library API from an iOS app or framework instead. In the
browser the page loop drives one frame per animation frame; audio starts paused
because an `AudioContext` may only start from a user gesture. Onnxruntime-web
suspends for real there, so the browser entry point uses a coroutine loop
instead of the desktop's blocking loop.

```shell
# JVM (macOS gets -XstartOnFirstThread automatically)
./gradlew :examples:waveform:jvmRun

# Native executable of the current host
./gradlew :examples:waveform:runMacosArm64   # or runMacosX64, runLinuxX64

# Browser (wasmJs)
./gradlew :examples:waveform:wasmJsBrowserDevelopmentRun
# or build the static site and serve it yourself:
./gradlew :examples:waveform:wasmJsBrowserDistribution
python3 -m http.server 8123 \
  --directory examples/waveform/build/dist/wasmJs/productionExecutable
```

The browser build stages the SDL/imgui/zstd Emscripten modules and the
`audio-io-kmp` Web Audio glue next to the page; the GTCRN model is already
inside the `gtcrn-kmp` wasm module, and webpack bundles `onnxruntime-web` and its
wasm runtime. The page initializes `zstd-kmp` before importing the Kotlin/Wasm
module because the embedded model is zstd-compressed. A `js` example is not
provided because sdl-kmp/imgui-kmp do not publish Kotlin/JS variants.

Headless runs:

```shell
SDL_VIDEO_DRIVER=dummy ./gradlew :examples:waveform:jvmRun --args='--frames 120'
GTCRN_KMP_FRAMES=120 SDL_VIDEO_DRIVER=dummy \
  ./examples/waveform/build/bin/macosArm64/debugExecutable/waveform.kexe
```

## Build and test

```shell
./gradlew :gtcrn-kmp:jvmTest
./gradlew :gtcrn-kmp:compileKotlinJs
./gradlew :gtcrn-kmp:compileKotlinMacosArm64   # or the matching host target
./gradlew :gtcrn-kmp:iosSimulatorArm64Test     # iOS simulator on a macOS host
./gradlew :gtcrn-kmp:linkDebugTestIosArm64     # device + Intel simulator link check
./gradlew :gtcrn-kmp:linkDebugTestIosX64
./gradlew :examples:waveform:jvmRun
./gradlew :examples:waveform:wasmJsBrowserDistribution
```

`gtcrn-kmp:jvmTest` includes:

- FFT round-trip and window-constant-overlap-add checks;
- a model-free STFT/ISTFT identity test at several chunk sizes;
- an embedded-model inference smoke test, shared with the native/iOS tests;
- a golden test against 1 s of audio processed by the official ONNX model with
  ONNX Runtime in Python (`tools/generate_golden.py`), including the exact
  streaming caches;
- a chunking test proving the output does not depend on read sizes;
- a frame-denoiser test proving `GtcrnDenoiser` produces the same samples as the
  offline `enhance` path.

Regenerate the golden vectors after changing the DSP:

```shell
python3 tools/generate_golden.py
```

## Publishing and CI

The module is configured with the Maven Central publishing plugin. Credentials
and signing are read from the usual Gradle properties
(`mavenCentralUsername`, `mavenCentralPassword`, `signing.*`). Signing is only
enabled when `signing.keyId` is present, so local/PR publication tests run
unsigned.

GitHub Actions:

- `.github/workflows/test.yml` is manual and builds and tests each platform,
  publishing the library to Maven Local on that runner with the repository's
  `SIGNING_*` secrets and verifying the generated signatures.
- `.github/workflows/publish.yml` is manual and publishes the signed artifacts
  to Maven Central: macOS publishes metadata, JVM, Android, js, wasmJs, macOS
  and iOS klibs; Linux publishes linuxX64, linuxArm64 and mingwX64.

The release workflow expects `MAVEN_CENTRAL_USERNAME`,
`MAVEN_CENTRAL_PASSWORD`, `SIGNING_KEY` (base64 PGP secret key ring),
`SIGNING_KEY_ID` and `SIGNING_PASSWORD` repository secrets.

## License

MIT for this library. The GTCRN model and its Python sources are MIT licensed by
Rong Xiaobin; see `models/LICENSE-GTCRN`.
