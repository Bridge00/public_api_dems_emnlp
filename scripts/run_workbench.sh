#!/bin/bash

# Loop from 0 to 100

RAW_DEMS_FLAG=""
USE_VAL_FLAG=""
MODEL_NAME=""
ND_FLAG=""
TIMEOUT_LIMIT=180
START_QID=0
END_QID=166
# # Check if --raw_dems argument is passed
# if [[ "$1" == "--raw_dems" ]]; then
#     RAW_DEMS_FLAG="--raw_dems"
#     echo "Raw DEMs flag will be included"
# fi
# if [[ "$2" == "--model_name" && -n "$3" ]]; then
#     MODEL_NAME="--model_name $3"
#     echo "Model name will be set to: $3"
# else
#     echo "Model name not specified"
# fi

# if [[ "$4" == "-nD" && "$5" =~ ^[0-9]+$ ]]; then
#     ND_FLAG="-nD $5"
#     echo "nD flag will be set to: $5"
# else
#     echo "nD flag not specified or invalid integer value"
# fi

# if [[ "$6" == "--use_val" ]]; then
#     USE_VAL_FLAG="--use_val"
#     echo "Use Val flag will be included"
# fi

#!/bin/bash

# Default paths for files (you can adjust these as needed)
DEFAULT_CSV_PATH="${Mainfolder}/results.csv"
DEFAULT_MODEL_NAME="default_model"

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --raw_dems)
            RAW_DEMS_FLAG="--raw_dems"
            echo "Raw DEMs flag will be included"
            shift  # Move past this argument
            ;;
        --model_agent)
            if [[ -n "$2" ]]; then
                MODEL_AGENT="--model_agent $2"
                MODEL_AGENT_VALUE="$2"
                echo "Model agent will be set to: $2"
                shift  # Move past the model name argument
            else
                echo "Error: --model_agent requires a value."
                exit 1
            fi
            shift  # Move past this argument
            ;;
        --model_of_gen_doc)
            if [[ -n "$2" ]]; then
                MODEL_OF_GEN_DOC="-m $2"
                echo "Model of gen doc will be set to: $2"
                shift  # Move past the model name argument
            else
                echo "Error: --model_of_gen_doc requires a value."
                exit 1
            fi
            shift  # Move past this argument
            ;;
        -nD)
            if [[ -n "$2" && "$2" =~ ^[0-9]+$ ]]; then
                ND_FLAG="-nD $2"
                ND_FLAG_VALUE="$2"
                echo "nD flag will be set to: $2"
                shift  # Move past the nD argument
            else
                ND_FLAG="-nD 1"
                ND_FLAG_VALUE=1
            fi
            shift  # Move past this argument
            ;;
        --use_val)
            USE_VAL_FLAG="--use_val"
            END_QID=399
            echo "Use Val flag will be included"
            shift  # Move past this argument
            ;;
        --initial_generate_with_online)
            INIT_GEN_W_ONLINE="--initial_generate_with_online"
            echo "INIT_GEN_W_ONLINE flag will be included"
            shift  # Move past this argument
            ;;
        --update)
            UPDATE_DOC="--update"
            echo "UPDATE DOC flag will be included"
            shift  # Move past this argument
            ;;
        --use_online_raw_dems)
            ONLINE_DEMS="--use_online_raw_dems"
            echo "ONLINE_DEMS flag will be included"
            shift  # Move past this argument
            ;;
        --online_dems_from_raw_dems)
            ONLINE_DEMS_FROM_RAW_DEMS="--online_dems_from_raw_dems"
            echo "ONLINE_DEMS_FROM_RAW_DEMS flag will be included"
            shift  # Move past this argument
            ;;
        --start_qid)
            if [[ -n "$2" && "$2" =~ ^[0-9]+$ && "$2" -ge 0 ]]; then
                START_QID=$2
                echo "Starting qid will be set to: $START_QID"
                shift  # Move past the start_qid argument
            else
                echo "Error: --start_qid requires a valid integer greater than or equal to 0."
                exit 1
            fi
            shift  # Move past this argument
            ;;
        --seed_of_gen_doc)
            if [[ -n "$2" && "$2" =~ ^[0-9]+$ ]]; then
                SEED=$2
                echo "Seed value will be set to: $SEED"
                shift  # Move past the seed argument
            else
                SEED=2003
            
            fi
            shift  # Move past this argument
            ;;
        --reasoning_effort)
            if [[ -n "$2"  ]]; then
                REASONING_EFFORT="--reasoning_effort $2"
                echo "reasoning effort flag will be set to: $2"
                shift  # Move past the nD argument
            else
                REASONING_EFFORT="--reasoning_effort medium"
                echo "reasoning effort flag will be set to: medium"
            fi
            shift
              # Move past this argument
            ;;
        --use_gt_doc)
            USE_GT_DOC="--use_gt_doc"
            echo "USE_GT_DOC flag will be included"
            shift  # Move past this argument
            ;;
        --include_examples_in_gt_doc)
            include_examples_in_gt_doc="--include_examples_in_gt_doc"
            echo "include_examples_in_gt_doc flag will be included"
            shift  # Move past this argument
            ;;
        --attach_dems_to_gen_doc)
            attach_dems_to_gen_doc="--attach_dems_to_gen_doc"
            echo "attach_dems_to_gen_doc flag will be included"
            shift  # Move past this argument
            ;;
        --selected_dems)
            selected_dems="--selected_dems"
            echo "selected_dems flag will be included"
            shift  # Move past this argument
            ;;
        --attach_lessons)
            attach_lessons="--attach_lessons"
            echo "attach_lessons flag will be included"
            shift  # Move past this argument
            ;;
        *)
            echo "Error: Unknown argument $1"
            exit 1
            ;;
    esac
done

# Check if Mainfolder is set, if not, set it to a default path
if [[ -z "$Mainfolder" ]]; then
    export Mainfolder="/Users/bhrijpatel/Documents/GitHub/api_demonstrations/results/simulation_using_history/workbench/"  # Default path
    echo "Mainfolder not set, using default: $Mainfolder"
else
    echo "Mainfolder is set to: $Mainfolder"
fi

REASONING_EFFORT_VALUE=$(echo "$REASONING_EFFORT" | awk '{print $2}')

# Base folder path (conditionally adjusted for reasoning_effort)
if [[ "$MODEL_AGENT_VALUE" == "o3-mini" && ( "$REASONING_EFFORT_VALUE" == "high" || "$REASONING_EFFORT_VALUE" == "low" ) ]]; then
    csv_file+="${Mainfolder}${MODEL_AGENT_VALUE}_for_api_agent_reasoning_${REASONING_EFFORT_VALUE}/"
else
    csv_file+="${Mainfolder}${MODEL_AGENT_VALUE}_for_api_agent/"
fi
# Build the CSV file path dynamically using flags
if [[ -n "$MODEL_AGENT" &&  -n "$SEED" ]]; then
    if [[ -n "$USE_GT_DOC" ]]; then
        #if [[ -n "$include_examples_in_gt_doc" ]]; then 
        csv_file+="use_ground_truth_doc/with_examples/"
        # else
        #     csv_file+="without_examples/"
        # fi
        csv_file+="seed_${SEED}/${SEED}.csv"
    else 
        if [[ -n "$selected_dems" ]]; then
            csv_file+="${ND_FLAG_VALUE}_selected_dems/"
        else
            csv_file+="${ND_FLAG_VALUE}_dems/"
        fi

        if [[ -n "$RAW_DEMS_FLAG" ]]; then
            csv_file+="raw_dems_${SEED}/"
        elif [[ -n "$ONLINE_DEMS" ]]; then

            if [[ -n "$ONLINE_DEMS_FROM_RAW_DEMS" ]]; then
                csv_file+="online_raw_dems_online_from_raw_dems_self_play_${SEED}/"
            else
                csv_file+="online_raw_dems_${SEED}/"
            fi

        else  
            csv_file+="${MODEL_AGENT_VALUE}_${SEED}/"
            if [[ -n "$attach_dems_to_gen_doc" ]]; then
                csv_file+="attached_offline_dems/"
            fi
            if [[ -n "$UPDATE_DOC" ]]; then
                if [[ -n "$ONLINE_DEMS_FROM_RAW_DEMS" ]]; then
                    csv_file+="updated_online_from_raw_dems_self_play/"
                else
                    csv_file+="updated/"
                fi
            fi
            if [[ -n "$INIT_GEN_W_ONLINE" ]]; then
            
                if [[ -n "$ONLINE_DEMS_FROM_RAW_DEMS" ]]; then
                    csv_file+="generated_with_online_dems_from_scratch_online_from_raw_dems_self_play/"
                else
                    csv_file+="generated_with_online_dems_from_scratch/"
                fi
            fi
            if [[ -n "$attach_lessons" ]]; then
                if [[ -n "$ONLINE_DEMS_FROM_RAW_DEMS" ]]; then
                    csv_file+="attached_lessons_online_from_raw_dems_self_play/"
                else
                    csv_file+="attached_lessons/"
                fi
            fi
        fi  
        csv_file+="${SEED}"
        if [[ -n "$USE_VAL_FLAG" ]]; then
            csv_file+="_trainq"
        fi
        csv_file+=".csv"
    fi
else
    # Fallback to a default file path if something is missing
    csv_file="${Mainfolder}results/default_results.csv"
fi

# Display the determined CSV file path
echo "Using CSV file: $csv_file"

# You can now use the `csv_file` variable for further processing in your script.


# # Determine the range for qid based on --use_val
# if [[ -n "$USE_VAL_FLAG" ]]; then
#     RANGE="{0..399}"
# else
#     RANGE="{0..166}"
# fi

echo $MODEL_AGENT


get_start_qid() {

    if [[ ! -f "$csv_file" ]]; then
        echo 0
        return
    fi

    # Count non-empty data lines (skip header)
    local last_qid=$(tail -n +2 "$csv_file" | awk 'NF' | wc -l)
    echo "$last_qid"
}

START_QID=$(get_start_qid)

echo ">$START_QID<"

START_QID="$(echo "$START_QID" | tr -d '[:space:]')"
echo $START_QID

# if ! [[ "$START_QID" =~ ^[0-9]+$ && "$END_QID" =~ ^[0-9]+$ ]]; then
#     echo "Error: START_QID or END_QID is not a valid integer."
#     exit 1
# fi

# if  [[ "$START_QID" =~ ^[0-9]+$  ]]; then
#     echo "START_QID is a valid integer."
   
# else
#     echo "START_QID IS NOT VALID" 
#     exit 1
# fi

# if  [[ "$END_QID" =~ ^[0-9]+$  ]]; then
#     echo "END_QID is a valid integer."
#     exit 1
# fi


if [[ $START_QID -gt $END_QID ]]; then
    echo "START_QID ($START_QID) is greater than END_QID ($END_QID). Exiting loop."
    exit 0
fi


# for qid in $(eval echo {$START_QID..$END_QID})
for ((qid=START_QID; qid<=END_QID; qid++)); do
    RETRY=true
    while $RETRY; do
    # Run your Python script with the --qid argument
        timeout $TIMEOUT_LIMIT python3 scripts/run_workbench.py --qid $qid  -seed $SEED $RAW_DEMS_FLAG $USE_VAL_FLAG $MODEL_AGENT $MODEL_OF_GEN_DOC $ND_FLAG  $INIT_GEN_W_ONLINE $UPDATE_DOC $ONLINE_DEMS $ONLINE_DEMS_FROM_RAW_DEMS $USE_GT_DOC $include_examples_in_gt_doc $attach_dems_to_gen_doc $attach_lessons --queries_path processed/queries_and_answers/all_queries_and_answers.csv $selected_dems $REASONING_EFFORT 
        #python3 scripts/agent_system/src/WB/scripts/inference/generate_results_by_id.py --qid $qid  $RAW_DEMS_FLAG $USE_VAL_FLAG $MODEL_NAME $ND_FLAG $INIT_GEN_W_ONLINE $UPDATE_DOC $ONLINE_DEMS $ONLINE_DEMS_FROM_RAW_DEMS $USE_GT_DOC $include_examples_in_gt_doc $attach_dems_to_gen_doc --queries_path processed/queries_and_answers/all_queries_and_answers.csv  -m 'gpt-4o'  --seed_of_gen_doc $SEED 
        if [[ $? -eq 124 ]]; then
            echo "Timeout reached! Restarting the program with the same configuration..."
            #exec $0 "$@"  # Restart the script with the same arguments
        else
            # If the Python script completed successfully (not a timeout), exit the retry loop
            echo "Python script completed successfully for qid $qid!"
            RETRY=false
        fi
    done
    #sleep 1

done