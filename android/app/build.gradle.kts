plugins { id("com.android.application") }

android {
    namespace = "ch.plum.fieldsofmistria"
    compileSdk = 35
    ndkVersion = "27.3.13750724"
    buildToolsVersion = "35.0.0"

    defaultConfig {
        applicationId = "ch.plum.fieldsofmistria"
        minSdk = 29
        targetSdk = 35
        versionCode = 10
        versionName = "0.1.7"
        ndk { abiFilters += "arm64-v8a" }
    }

    sourceSets {
        getByName("main") {
            java.srcDir("../../third_party/SDL3-3.4.8/android-project/app/src/main/java")
        }
    }

    buildFeatures { buildConfig = true }

    // 16-KiB page alignment on Android 15/16 requires uncompressed, 16-KiB aligned native libs
    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }

    val ks = System.getenv("FOM_KEYSTORE")
    signingConfigs {
        if (ks != null) create("own") {
            storeFile = file(ks)
            storePassword = System.getenv("FOM_KEYSTORE_PASSWORD")
            keyAlias = System.getenv("FOM_KEY_ALIAS")
            keyPassword = System.getenv("FOM_KEY_PASSWORD")
        }
    }

    buildTypes {
        getByName("debug") { isDebuggable = true }
        getByName("release") {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName(if (ks != null) "own" else "debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}
