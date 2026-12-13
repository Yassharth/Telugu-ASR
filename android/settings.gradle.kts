// The edge translation app (docs/TRANSLATION.md#devices-and-the-android-app).
//   :core  plain Kotlin/JVM: text processing, SentencePiece BPE, search, the ONNX Runtime translator. Its tests
//          (golden vectors, rule T1k) run on any JDK 17, no Android SDK needed: gradlew :core:test
//   :app   the Android app; included only when an Android SDK is configured (local.properties or ANDROID_HOME).
pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}

dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
    }
}

rootProject.name = "telugu-edge"
include(":core")

val sdkDir: String? = System.getenv("ANDROID_HOME") ?: System.getenv("ANDROID_SDK_ROOT")
    ?: file("local.properties").takeIf { it.exists() }?.let { f ->
        java.util.Properties().apply { f.reader().use { load(it) } }.getProperty("sdk.dir")
    }
if (sdkDir != null && file(sdkDir).isDirectory) {
    include(":app")
} else {
    println("No Android SDK configured: building :core only.")
}
