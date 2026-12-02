find_path(
    Indicators_INCLUDE_DIR
    NAMES indicators/progress_bar.hpp
)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(
    Indicators
    REQUIRED_VARS Indicators_INCLUDE_DIR
)

if(Indicators_FOUND AND NOT TARGET Indicators::Indicators)
    add_library(Indicators::Indicators INTERFACE IMPORTED)
    set_target_properties(
        Indicators::Indicators
        PROPERTIES
            INTERFACE_INCLUDE_DIRECTORIES "${Indicators_INCLUDE_DIR}"
    )
endif()

mark_as_advanced(Indicators_INCLUDE_DIR)
