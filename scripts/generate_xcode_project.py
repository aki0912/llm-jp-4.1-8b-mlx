#!/usr/bin/env python3
"""Generate a clean iOS + macOS multiplatform Xcode project (`ios/LLMJpMobile.xcodeproj`)
that consumes the local `LLMJpMobileKit` Swift package (Rust Tokenizer XCFramework + MLX + Core ML).
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJ_DIR = ROOT / "ios" / "LLMJpMobile.xcodeproj"

PBXPROJ = r"""// !$*UTF8*$!
{
	archiveVersion = 1;
	classes = {
	};
	objectVersion = 56;
	objects = {

/* Begin PBXBuildFile section */
		AA0000010000000000000001 /* LLMJpMobileApp.swift in Sources */ = {isa = PBXBuildFile; fileRef = BB0000010000000000000001 /* LLMJpMobileApp.swift */; };
		AA0000020000000000000001 /* LLMJpCore in Frameworks */ = {isa = PBXBuildFile; productRef = CC0000010000000000000001 /* LLMJpCore */; };
		AA0000030000000000000001 /* LLMJpAppUI in Frameworks */ = {isa = PBXBuildFile; productRef = CC0000020000000000000001 /* LLMJpAppUI */; };
/* End PBXBuildFile section */

/* Begin PBXFileReference section */
		BB0000010000000000000001 /* LLMJpMobileApp.swift */ = {isa = PBXFileReference; lastKnownFileType = sourcecode.swift; path = LLMJpMobileApp.swift; sourceTree = "<group>"; };
		BB0000020000000000000001 /* Info.plist */ = {isa = PBXFileReference; lastKnownFileType = text.plist.xml; path = Info.plist; sourceTree = "<group>"; };
		BB0000030000000000000001 /* LLMJpMobile.entitlements */ = {isa = PBXFileReference; lastKnownFileType = text.plist.entitlements; path = LLMJpMobile.entitlements; sourceTree = "<group>"; };
		BB0000040000000000000001 /* LLMJpMobile.app */ = {isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = LLMJpMobile.app; sourceTree = BUILT_PRODUCTS_DIR; };
/* End PBXFileReference section */

/* Begin PBXFrameworksBuildPhase section */
		DD0000010000000000000001 /* Frameworks */ = {
			isa = PBXFrameworksBuildPhase;
			buildActionMask = 2147483647;
			files = (
				AA0000020000000000000001 /* LLMJpCore in Frameworks */,
				AA0000030000000000000001 /* LLMJpAppUI in Frameworks */,
			);
			runOnlyForDeploymentPostprocessing = 0;
		};
/* End PBXFrameworksBuildPhase section */

/* Begin PBXGroup section */
		EE0000010000000000000001 = {
			isa = PBXGroup;
			children = (
				EE0000020000000000000001 /* App */,
				EE0000030000000000000001 /* Products */,
			);
			sourceTree = "<group>";
		};
		EE0000020000000000000001 /* App */ = {
			isa = PBXGroup;
			children = (
				BB0000010000000000000001 /* LLMJpMobileApp.swift */,
				BB0000020000000000000001 /* Info.plist */,
				BB0000030000000000000001 /* LLMJpMobile.entitlements */,
			);
			path = App;
			sourceTree = "<group>";
		};
		EE0000030000000000000001 /* Products */ = {
			isa = PBXGroup;
			children = (
				BB0000040000000000000001 /* LLMJpMobile.app */,
			);
			name = Products;
			sourceTree = "<group>";
		};
/* End PBXGroup section */

/* Begin PBXNativeTarget section */
		FF0000010000000000000001 /* LLMJpMobile */ = {
			isa = PBXNativeTarget;
			buildConfigurationList = 110000020000000000000001 /* Build configuration list for PBXNativeTarget "LLMJpMobile" */;
			buildPhases = (
				220000010000000000000001 /* Sources */,
				DD0000010000000000000001 /* Frameworks */,
				220000020000000000000001 /* Resources */,
			);
			buildRules = (
			);
			dependencies = (
			);
			name = LLMJpMobile;
			packageProductDependencies = (
				CC0000010000000000000001 /* LLMJpCore */,
				CC0000020000000000000001 /* LLMJpAppUI */,
			);
			productName = LLMJpMobile;
			productReference = BB0000040000000000000001 /* LLMJpMobile.app */;
			productType = "com.apple.product-type.application";
		};
/* End PBXNativeTarget section */

/* Begin PBXProject section */
		330000010000000000000001 /* Project object */ = {
			isa = PBXProject;
			attributes = {
				BuildIndependentTargetsInParallel = 1;
				LastSwiftUpdateCheck = 1600;
				LastUpgradeCheck = 1600;
			};
			buildConfigurationList = 110000010000000000000001 /* Build configuration list for PBXProject "LLMJpMobile" */;
			compatibilityVersion = "Xcode 14.0";
			developmentRegion = ja;
			hasScannedForEncodings = 0;
			knownRegions = (
				ja,
				en,
				Base,
			);
			mainGroup = EE0000010000000000000001;
			packageReferences = (
				440000010000000000000001 /* XCLocalSwiftPackageReference "LLMJpMobileKit" */,
			);
			productRefGroup = EE0000030000000000000001 /* Products */;
			projectDirPath = "";
			projectRoot = "";
			targets = (
				FF0000010000000000000001 /* LLMJpMobile */,
			);
		};
/* End PBXProject section */

/* Begin PBXResourcesBuildPhase section */
		220000020000000000000001 /* Resources */ = {
			isa = PBXResourcesBuildPhase;
			buildActionMask = 2147483647;
			files = (
			);
			runOnlyForDeploymentPostprocessing = 0;
		};
/* End PBXResourcesBuildPhase section */

/* Begin PBXSourcesBuildPhase section */
		220000010000000000000001 /* Sources */ = {
			isa = PBXSourcesBuildPhase;
			buildActionMask = 2147483647;
			files = (
				AA0000010000000000000001 /* LLMJpMobileApp.swift in Sources */,
			);
			runOnlyForDeploymentPostprocessing = 0;
		};
/* End PBXSourcesBuildPhase section */

/* Begin XCBuildConfiguration section */
		550000010000000000000001 /* Debug */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				ALWAYS_SEARCH_USER_PATHS = NO;
				CLANG_ENABLE_MODULES = YES;
				CLANG_ENABLE_OBJC_ARC = YES;
				ENABLE_STRICT_OBJC_MSGSEND = YES;
				GCC_OPTIMIZATION_LEVEL = 0;
				IPHONEOS_DEPLOYMENT_TARGET = 18.0;
				MACOSX_DEPLOYMENT_TARGET = 15.0;
				MTL_ENABLE_DEBUG_INFO = INCLUDE_SOURCE;
				ONLY_ACTIVE_ARCH = YES;
				SDKROOT = auto;
				SWIFT_ACTIVE_COMPILATION_CONDITIONS = "DEBUG $(inherited)";
				SWIFT_OPTIMIZATION_LEVEL = "-Onone";
				SWIFT_VERSION = 6.0;
			};
			name = Debug;
		};
		550000020000000000000001 /* Release */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				ALWAYS_SEARCH_USER_PATHS = NO;
				CLANG_ENABLE_MODULES = YES;
				CLANG_ENABLE_OBJC_ARC = YES;
				ENABLE_NS_ASSERTIONS = NO;
				ENABLE_STRICT_OBJC_MSGSEND = YES;
				IPHONEOS_DEPLOYMENT_TARGET = 18.0;
				MACOSX_DEPLOYMENT_TARGET = 15.0;
				SDKROOT = auto;
				SWIFT_COMPILATION_MODE = wholemodule;
				SWIFT_VERSION = 6.0;
			};
			name = Release;
		};
		550000030000000000000001 /* Debug */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				"CODE_SIGN_ENTITLEMENTS[sdk=iphoneos*]" = App/LLMJpMobile.entitlements;
				"CODE_SIGN_ENTITLEMENTS[sdk=iphonesimulator*]" = App/LLMJpMobile.entitlements;
				CODE_SIGN_STYLE = Automatic;
				CURRENT_PROJECT_VERSION = 1;
				ENABLE_APP_SANDBOX = NO;
				GENERATE_INFOPLIST_FILE = YES;
				INFOPLIST_FILE = App/Info.plist;
				INFOPLIST_KEY_UIApplicationSceneManifest_Generation = YES;
				INFOPLIST_KEY_UILaunchScreen_Generation = YES;
				INFOPLIST_KEY_UISupportedInterfaceOrientations_iPhone = "UIInterfaceOrientationPortrait UIInterfaceOrientationLandscapeLeft UIInterfaceOrientationLandscapeRight";
				LD_RUNPATH_SEARCH_PATHS = (
					"$(inherited)",
					"@executable_path/Frameworks",
				);
				MARKETING_VERSION = 0.1.0;
				PRODUCT_BUNDLE_IDENTIFIER = "jp.llmjp.mobile.demo";
				PRODUCT_NAME = "$(TARGET_NAME)";
				SUPPORTED_PLATFORMS = "iphoneos iphonesimulator macosx";
				SUPPORTS_MACCATALYST = NO;
				TARGETED_DEVICE_FAMILY = "1,2";
			};
			name = Debug;
		};
		550000040000000000000001 /* Release */ = {
			isa = XCBuildConfiguration;
			buildSettings = {
				"CODE_SIGN_ENTITLEMENTS[sdk=iphoneos*]" = App/LLMJpMobile.entitlements;
				"CODE_SIGN_ENTITLEMENTS[sdk=iphonesimulator*]" = App/LLMJpMobile.entitlements;
				CODE_SIGN_STYLE = Automatic;
				CURRENT_PROJECT_VERSION = 1;
				ENABLE_APP_SANDBOX = NO;
				GENERATE_INFOPLIST_FILE = YES;
				INFOPLIST_FILE = App/Info.plist;
				INFOPLIST_KEY_UIApplicationSceneManifest_Generation = YES;
				INFOPLIST_KEY_UILaunchScreen_Generation = YES;
				INFOPLIST_KEY_UISupportedInterfaceOrientations_iPhone = "UIInterfaceOrientationPortrait UIInterfaceOrientationLandscapeLeft UIInterfaceOrientationLandscapeRight";
				LD_RUNPATH_SEARCH_PATHS = (
					"$(inherited)",
					"@executable_path/Frameworks",
				);
				MARKETING_VERSION = 0.1.0;
				PRODUCT_BUNDLE_IDENTIFIER = "jp.llmjp.mobile.demo";
				PRODUCT_NAME = "$(TARGET_NAME)";
				SUPPORTED_PLATFORMS = "iphoneos iphonesimulator macosx";
				SUPPORTS_MACCATALYST = NO;
				TARGETED_DEVICE_FAMILY = "1,2";
			};
			name = Release;
		};
/* End XCBuildConfiguration section */

/* Begin XCConfigurationList section */
		110000010000000000000001 /* Build configuration list for PBXProject "LLMJpMobile" */ = {
			isa = XCConfigurationList;
			buildConfigurations = (
				550000010000000000000001 /* Debug */,
				550000020000000000000001 /* Release */,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Release;
		};
		110000020000000000000001 /* Build configuration list for PBXNativeTarget "LLMJpMobile" */ = {
			isa = XCConfigurationList;
			buildConfigurations = (
				550000030000000000000001 /* Debug */,
				550000040000000000000001 /* Release */,
			);
			defaultConfigurationIsVisible = 0;
			defaultConfigurationName = Release;
		};
/* End XCConfigurationList section */

/* Begin XCLocalSwiftPackageReference section */
		440000010000000000000001 /* XCLocalSwiftPackageReference "LLMJpMobileKit" */ = {
			isa = XCLocalSwiftPackageReference;
			relativePath = LLMJpMobileKit;
		};
/* End XCLocalSwiftPackageReference section */

/* Begin XCSwiftPackageProductDependency section */
		CC0000010000000000000001 /* LLMJpCore */ = {
			isa = XCSwiftPackageProductDependency;
			package = 440000010000000000000001 /* XCLocalSwiftPackageReference "LLMJpMobileKit" */;
			productName = LLMJpCore;
		};
		CC0000020000000000000001 /* LLMJpAppUI */ = {
			isa = XCSwiftPackageProductDependency;
			package = 440000010000000000000001 /* XCLocalSwiftPackageReference "LLMJpMobileKit" */;
			productName = LLMJpAppUI;
		};
/* End XCSwiftPackageProductDependency section */
	};
	rootObject = 330000010000000000000001 /* Project object */;
}
"""


def main() -> None:
    PROJ_DIR.mkdir(parents=True, exist_ok=True)
    pbx = PROJ_DIR / "project.pbxproj"
    pbx.write_text(PBXPROJ, encoding="utf-8")
    print(f"Generated Xcode project: {pbx}")


if __name__ == "__main__":
    main()
