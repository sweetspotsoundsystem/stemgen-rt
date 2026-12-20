cmake_minimum_required(VERSION 3.22)
cmake_policy(SET CMP0091 NEW)
project(AudioPlugin VERSION 0.9.0)
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "A 64-bit host is required")
endif()
if(WIN32 AND (NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" OR NOT MSVC_CXX_ARCHITECTURE_ID STREQUAL "x64"))
  message(FATAL_ERROR "Windows builds require x64 MSVC")
endif()
set(MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../model/balanced" CACHE PATH "Balanced native weight directory")
set(RUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/runtime" CACHE PATH "Source-matched C++ runtime")
set(JUCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../libs/juce" CACHE PATH "JUCE 8.0.11 source")
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
set(CMAKE_CXX_EXTENSIONS NO)

if(NOT IS_DIRECTORY "${MODEL_DIR}")
  message(FATAL_ERROR "Run python scripts/download-balanced-model.py from the project root first")
endif()

foreach(key IN ITEMS RUNTIME_DIR MODEL_DIR)
  if(NOT IS_DIRECTORY "${${key}}")
    message(FATAL_ERROR "Missing ${key} directory")
  endif()
endforeach()
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/model.json" contract)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS model.json)
string(JSON release GET "${contract}" release)
if(NOT release STREQUAL "v${PROJECT_VERSION}")
  message(FATAL_ERROR "Plug-in and Balanced versions differ")
endif()
function(validate path expected)
  file(SHA256 "${path}" got)
  if(NOT got STREQUAL expected)
    message(FATAL_ERROR "File identity mismatch at ${path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endfunction()

foreach(header IN ITEMS fused_chain.h fused_specialists.h fixed_fourier.h
                        hop_transfer.h stem_attention_transfer.h band_state_transfer.h)
  string(JSON hash GET "${contract}" headers "${header}")
  validate("${RUNTIME_DIR}/${header}" "${hash}")
endforeach()
string(JSON manifest GET "${contract}" manifest)
validate("${MODEL_DIR}/manifest.json" "${manifest}")
foreach(key IN ITEMS network head)
  string(JSON ${key}_hash GET "${contract}" model files "${key}.dat" sha256)
  string(JSON ${key}_bytes GET "${contract}" model files "${key}.dat" bytes)
  validate("${MODEL_DIR}/${key}.dat" "${${key}_hash}")
endforeach()
file(SIZE "${MODEL_DIR}/manifest.json" manifest_bytes)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/balanced-pytorch.json" reference)
string(JSON fixture_hash GET "${reference}" sha256)
string(JSON reference_model GET "${reference}" manifest)
if(NOT reference_model STREQUAL manifest)
  message(FATAL_ERROR "Unexpected waveform reference")
endif()
set(fixture "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/balanced-pytorch.bin")
validate("${fixture}" "${fixture_hash}")
configure_file(src/Identity.h.in generated/Identity.h @ONLY)

if(NOT EXISTS "${JUCE_ROOT}/CMakeLists.txt")
  include(FetchContent)
  FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
    GIT_TAG c352e2489000ffeb9e397051377d75eef2efe641 SOURCE_DIR "${JUCE_ROOT}")
  FetchContent_MakeAvailable(JUCE)
endif()
if(NOT TARGET juce::juce_audio_processors)
  add_subdirectory("${JUCE_ROOT}" juce EXCLUDE_FROM_ALL)
endif()

set(formats VST3 Standalone)
set(generate_manifest TRUE)
if(APPLE)
  list(APPEND formats AU)
  set(generate_manifest FALSE)
endif()
juce_add_plugin(AudioPlugin COMPANY_NAME "Sweet Spot"
  PLUGIN_MANUFACTURER_CODE Swee PLUGIN_CODE Stem
  BUNDLE_ID "com.sweetspot.StemgenRT"
  PRODUCT_NAME "StemgenRT"
  VST3_AUTO_MANIFEST ${generate_manifest} COPY_PLUGIN_AFTER_BUILD FALSE
  FORMATS ${formats})
set(logo "${CMAKE_CURRENT_SOURCE_DIR}/../plugin/assets/logo.png")
juce_add_binary_data(Brand NAMESPACE Artwork SOURCES "${logo}")
target_sources(AudioPlugin PRIVATE src/Processor.cpp src/Engine.cpp src/Kernel.cpp)
target_include_directories(AudioPlugin PRIVATE src "${CMAKE_CURRENT_SOURCE_DIR}/../plugin/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
target_include_directories(AudioPlugin SYSTEM PRIVATE "${RUNTIME_DIR}")
target_link_libraries(AudioPlugin PRIVATE Brand juce::juce_audio_utils juce::juce_cryptography)
target_compile_definitions(AudioPlugin PUBLIC JUCE_VST3_CAN_REPLACE_VST2=0)
if(MSVC)
  target_compile_options(AudioPlugin PRIVATE "$<$<CONFIG:Release>:/Zi>")
  target_compile_options(AudioPlugin_VST3 PRIVATE "$<$<CONFIG:Release>:/Zi>")
  target_link_options(AudioPlugin_VST3 PRIVATE "$<$<CONFIG:Release>:/DEBUG:FULL>"
    "$<$<CONFIG:Release>:/OPT:REF>" "$<$<CONFIG:Release>:/OPT:ICF>"
    "$<$<CONFIG:Release>:/PDBALTPATH:%_PDB%>")
  set_target_properties(AudioPlugin_VST3 PROPERTIES PDB_NAME StemgenRT-VST3
    PDB_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/windows-symbols/$<CONFIG>")
endif()
set(notices "${CMAKE_CURRENT_SOURCE_DIR}/../licenses")
set(verifier "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/VerifyBalancedBundle.cmake")
foreach(format IN LISTS formats)
  set(target AudioPlugin_${format})
  if(APPLE)
    set(resources "$<TARGET_BUNDLE_DIR:${target}>/Contents/Resources/Balanced")
  elseif(format STREQUAL "VST3")
    set(resources "$<TARGET_FILE_DIR:${target}>/../Resources/Balanced")
  else()
    set(resources "$<TARGET_FILE_DIR:${target}>/Resources/Balanced")
  endif()
  add_custom_command(TARGET ${target} POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${resources}"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      "${MODEL_DIR}/manifest.json" "${MODEL_DIR}/network.dat" "${MODEL_DIR}/head.dat" "${resources}"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory "${notices}" "${resources}/../licenses"
    VERBATIM)
  if(APPLE)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND /usr/bin/codesign --force --sign - "$<TARGET_BUNDLE_DIR:${target}>"
      COMMAND /usr/bin/codesign --verify --strict "$<TARGET_BUNDLE_DIR:${target}>" VERBATIM)
  endif()
endforeach()
if(APPLE)
  add_custom_target(StemgenRT_VerifyMacBundles
    COMMAND "${CMAKE_COMMAND}" "-DSTEMGENRT_BUNDLE_PATH=$<TARGET_BUNDLE_DIR:AudioPlugin_VST3>"
      -DSTEMGENRT_VERIFY_ONLY=ON -P "${verifier}"
    COMMAND "${CMAKE_COMMAND}" "-DSTEMGENRT_BUNDLE_PATH=$<TARGET_BUNDLE_DIR:AudioPlugin_AU>"
      -DSTEMGENRT_VERIFY_ONLY=ON -P "${verifier}"
    DEPENDS AudioPlugin_VST3 AudioPlugin_AU VERBATIM)
endif()

juce_add_console_app(PlaybackCheck PRODUCT_NAME "PlaybackCheck")
target_sources(PlaybackCheck PRIVATE tests/PlaybackCheck.cpp)
target_link_libraries(PlaybackCheck PRIVATE juce::juce_audio_processors juce::juce_cryptography)
target_compile_definitions(PlaybackCheck PRIVATE JUCE_PLUGINHOST_VST3=1)
target_include_directories(PlaybackCheck PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated")
foreach(target IN ITEMS AudioPlugin PlaybackCheck)
  target_compile_definitions(${target} PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
  target_link_libraries(${target} PRIVATE juce::juce_recommended_config_flags)
endforeach()
if(MSVC)
  target_link_libraries(PlaybackCheck PRIVATE avrt)
  target_link_libraries(AudioPlugin PRIVATE avrt)
  # Keep the CPU support test, UI and fail-safe path baseline x64.
  set_source_files_properties(src/Kernel.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise;/W3;/WX;/permissive-;/utf-8")
  set_source_files_properties(src/Engine.cpp src/Processor.cpp tests/PlaybackCheck.cpp
    PROPERTIES COMPILE_OPTIONS "/W4;/WX;/permissive-;/utf-8")
else()
  set_source_files_properties(src/Kernel.cpp src/Engine.cpp src/Processor.cpp tests/PlaybackCheck.cpp
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-Wall;-Wextra;-Werror")
endif()
enable_testing()
get_target_property(bundle AudioPlugin_VST3 JUCE_PLUGIN_ARTEFACT_FILE)
add_test(NAME waveform COMMAND PlaybackCheck "${bundle}" "${fixture}" check)
add_test(NAME missing_or_damaged_model COMMAND "${CMAKE_COMMAND}"
    "-DBUNDLE=${bundle}" "-DHOST=$<TARGET_FILE:PlaybackCheck>" "-DFIXTURE=${fixture}"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CheckBalancedFallback.cmake")
if(APPLE OR WIN32)
  add_test(NAME bundle_identity COMMAND "${CMAKE_COMMAND}"
    "-DSTEMGENRT_BUNDLE_PATH=${bundle}" -DSTEMGENRT_VERIFY_ONLY=ON -P "${verifier}")
endif()
