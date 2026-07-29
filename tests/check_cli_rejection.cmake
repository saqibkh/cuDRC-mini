if(NOT DEFINED PROGRAM)
    message(FATAL_ERROR "PROGRAM is required")
endif()

execute_process(
    COMMAND "${PROGRAM}" 1 1 1 -1 1
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error
)

if(result EQUAL 0)
    message(FATAL_ERROR "negative thread count was accepted")
endif()

string(FIND "${error}" "threads must be a positive integer" match_position)
if(match_position EQUAL -1)
    message(FATAL_ERROR
            "negative thread count failed for the wrong reason: ${error}")
endif()
