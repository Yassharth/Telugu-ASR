import java.net.URI
import java.security.MessageDigest

plugins {
    id("com.android.application")
    kotlin("android")
}

// VAD + ASR: sherpa-onnx, the same release as the Python runner (2.0.4), in its build with ONNX Runtime linked in.
// Its shared-library build binds ORT 1.28.2 by versioned symbols and no official onnxruntime-android has that
// version, so the MT's ONNX Runtime (below) cannot be shared with it (docs/TRANSLATION.md, 2026-12-13 clarification).
val sherpaVersion = "2.0.4"
val sherpaAar = "sherpa-onnx-static-link-onnxruntime-$sherpaVersion.aar"
val sherpaSha256 = "0a8a733aeec4da28f0a22375606ee1c7d8b9c7125babd707a9a0d4e3a3975087"
val sherpaFile = file("libs/$sherpaAar")

fun sha256(f: File): String = MessageDigest.getInstance("SHA-256").let { md ->
    f.inputStream().use { s ->
        val buf = ByteArray(1 shl 20)
        while (true) {
            val n = s.read(buf)
            if (n < 0) break
            md.update(buf, 0, n)
        }
    }
    md.digest().joinToString("") { "%02x".format(it) }
}

if (!sherpaFile.exists() || sha256(sherpaFile) != sherpaSha256) {
    sherpaFile.parentFile.mkdirs()
    val url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v$sherpaVersion/$sherpaAar"
    logger.lifecycle("Downloading $url")
    URI(url).toURL().openStream().use { input -> sherpaFile.outputStream().use { input.copyTo(it) } }
    check(sha256(sherpaFile) == sherpaSha256) { "$sherpaAar: sha256 mismatch" }
}

android {
    namespace = "teluguasr.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "teluguasr.app"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "translate-te-v1"
        ndk {
            abiFilters += listOf("arm64-v8a") // 64-bit phones; sherpa's arm64 build is the static one
        }
    }

    buildTypes {
        release {
            // Measure with this build: a debuggable app runs Kotlin slower. Signed with the debug key so that it
            // installs without a keystore; it is a demo, not a store release.
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    sourceSets["main"].assets.srcDir("../core/src/test/resources") // golden/ for the on-device self-test

    packaging {
        jniLibs.useLegacyPackaging = false
        // Not shipped (abiFilters above), and sherpa's x86 build is not the static one: its libonnxruntime.so would
        // collide with onnxruntime-android's during the merge, which runs before the ABI filter.
        jniLibs.excludes += listOf("lib/x86/**", "lib/x86_64/**", "lib/armeabi-v7a/**")
    }
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    implementation(project(":core"))
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.23.2") // MT; the Python runner's version
    implementation(files(sherpaFile))
}
