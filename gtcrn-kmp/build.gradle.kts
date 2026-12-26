import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.kotlin.multiplatform)
    alias(libs.plugins.android.kmp.library)
    alias(libs.plugins.maven.publish)
    alias(libs.plugins.embedresource)
}

group = "cn.enaium.gtcrn"
version = "1.0.0"

kotlin {
    // ==================== JVM ====================
    jvm {
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_21)
        }
        testRuns["test"].executionTask.configure {
            useJUnitPlatform()
        }
    }

    // ==================== Android ====================
    // onnxruntime-kmp resolves the official onnxruntime-android AAR for this
    // target; no extra setup is needed.
    android {
        namespace = "cn.enaium.gtcrn"
        compileSdk = 37
        minSdk = 24

        compilations.configureEach {
            compileTaskProvider.configure {
                compilerOptions {
                    jvmTarget.set(JvmTarget.JVM_21)
                }
            }
        }
    }

    // ==================== Web ====================
    // The ONNX Runtime web backend is promise based, which is why the whole
    // inference API is a suspend function. Both Kotlin/JS and Kotlin/Wasm get
    // the same common implementation; onnxruntime-kmp publishes both variants.
    js {
        browser()
    }

    wasmJs {
        browser()
    }

    // ==================== Native ====================
    // The targets onnxruntime-kmp publishes a runtime for. The archive is
    // embedded in its klib, so this module only depends on the artifact.
    macosArm64()
    macosX64()

    // onnxruntime-kmp 1.1.0 embeds the official iOS static xcframework and
    // links its frameworks, so these targets only need the dependency. The
    // prebuilt runtime uses iOS 15.1 APIs; apps consuming the klib must target
    // iOS 15.1 or newer.
    iosArm64()
    iosX64()
    iosSimulatorArm64()

    linuxX64()
    linuxArm64()

    mingwX64()

    sourceSets {
        commonMain {
            dependencies {
                // onnxruntime-kmp's API (Env, Session, FloatTensor) is part of
                // this module's startup path, and consumers may want to inspect
                // sessions themselves.
                api(libs.onnxruntime.kmp)
            }
        }

        commonTest {
            dependencies {
                implementation(libs.kotlin.test)
                implementation(libs.kotlinx.coroutines.core)
            }
        }

        jvmTest {
            dependencies {
                implementation(libs.junit.jupiter)
                runtimeOnly(libs.junit.platform.launcher)
            }
        }
    }
}

// ==================== Embedded model ====================
// The streaming model is compiled into the library: the plugin embeds every
// file below src/commonMain/resources, generates the `Resources` facade in the
// configured package and adds the decoding runtime, so consumers never read the
// model from a file system, a classpath or a platform bundle.
embedres {
    packageName.set("cn.enaium.gtcrn.model")
    // Uncompressed on purpose: the runtime's pure Kotlin inflater (the one the
    // Kotlin/Native klib uses) rejects the plugin's zlib stream for a payload
    // this size when consumed from a klib. The JVM target would not hit it, but
    // storing the bytes as they are works on every target and the model is
    // embedded anyway.
    compression {
        enabled.set(false)
    }
}

// ==================== Publishing ====================
// Releases are signed only when the release workflow passes the key. The test
// workflow publishes unsigned artifacts to Maven Local, so it also works for
// pull requests that have no repository secrets.
val releaseSigning = providers.gradleProperty("signing.keyId").orNull?.isNotBlank() == true

mavenPublishing {
    publishToMavenCentral(automaticRelease = true)
    if (releaseSigning) {
        signAllPublications()
    }

    coordinates(
        groupId = group.toString(),
        artifactId = "gtcrn-kmp",
        version = null,
    )

    pom {
        name.set("gtcrn-kmp")
        description.set(
            "Kotlin Multiplatform streaming speech enhancement with the GTCRN ONNX model.",
        )
        url.set("https://github.com/Enaium/gtcrn-kmp")
        inceptionYear.set("2026")

        licenses {
            license {
                name.set("MIT")
                url.set("https://opensource.org/licenses/MIT")
                distribution.set("repo")
            }
        }

        developers {
            developer {
                id.set("Enaium")
            }
        }

        scm {
            url.set("https://github.com/Enaium/gtcrn-kmp")
            connection.set("scm:git:git@github.com:Enaium/gtcrn-kmp.git")
            developerConnection.set("scm:git:git@github.com:Enaium/gtcrn-kmp.git")
        }

        issueManagement {
            system.set("GitHub")
            url.set("https://github.com/Enaium/gtcrn-kmp/issues")
        }
    }
}
