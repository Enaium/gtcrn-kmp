plugins {
    alias(libs.plugins.kotlin.multiplatform) apply false
    alias(libs.plugins.android.kmp.library) apply false
    alias(libs.plugins.maven.publish) apply false
    alias(libs.plugins.embedresource) apply false
}

allprojects {
    group = "cn.enaium.gtcrn"
    version = "1.0.2"
}
