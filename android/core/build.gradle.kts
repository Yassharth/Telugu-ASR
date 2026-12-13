plugins {
    kotlin("jvm")
}

kotlin {
    jvmToolchain(17)
}

val ortVersion = "1.23.2" // the Python runner's onnxruntime (runner/requirements.txt)

dependencies {
    // The ONNX Runtime Java API: the app supplies onnxruntime-android at run time, the tests the desktop build.
    compileOnly("com.microsoft.onnxruntime:onnxruntime:$ortVersion")
    testImplementation("com.microsoft.onnxruntime:onnxruntime:$ortVersion")
    testImplementation(kotlin("test"))
}

tasks.test {
    useJUnitPlatform()
    systemProperty("edge.repo", rootProject.projectDir.parentFile.absolutePath)
    systemProperty("edge.mtParity", (findProperty("mtParity") ?: "-1").toString())
    maxHeapSize = "4g"
    outputs.upToDateWhen { false }
    testLogging {
        events("passed", "failed", "skipped")
        showStandardStreams = true
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}
