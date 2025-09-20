#!/bin/bash

# Loop from 0 to 100

RAW_DEMS_FLAG=""
USE_VAL_FLAG=""
MODEL_NAME=""
ND_FLAG=""
SEED_LIST=()  


DEFAULT_SEEDS=(2003 2004 2005)


# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
         --dataset)
            if [[ -n "$2" ]]; then
                DATASET="--dataset $2"
                DATASET_VAL="$2"
                echo "Dataset will be set to: $2"
                shift  # Move past the model name argument
            else
                echo "Dataset will be set to: workbench"
                exit 1
            fi
            shift  # Move past this argument
            ;;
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
                MODEL_OF_GEN_DOC="--model_of_gen_doc $2"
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
        --seeds)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                if [[ "$1" =~ ^[0-9]+$ ]]; then
                    SEED_LIST+=("$1")
                else
                    echo "Invalid seed value: $1"
                    exit 1
                fi
                shift
            done
            echo "Seed list provided: ${SEED_LIST[@]}"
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

# Launch one job per seed in parallel
for SEED in "${SEED_LIST[@]}"; do
    echo "Launching job with seed: $SEED"

    # Rebuild COMMON_ARGS for each seed
    COMMON_ARGS="$RAW_DEMS_FLAG $USE_VAL_FLAG $MODEL_AGENT $MODEL_OF_GEN_DOC $ND_FLAG $INIT_GEN_W_ONLINE $UPDATE_DOC $ONLINE_DEMS $ONLINE_DEMS_FROM_RAW_DEMS $USE_GT_DOC $include_examples_in_gt_doc $attach_dems_to_gen_doc $attach_lessons $selected_dems $REASONING_EFFORT --seed_of_gen_doc $SEED"

    if [[ "$DATASET_VAL" == "workbench" ]]; then
        ./scripts/run_workbench.sh $COMMON_ARGS 
    elif [[ "$DATASET_VAL" == "taubench" ]]; then
        python3 scripts/run_taubench.py $COMMON_ARGS 
    else
        ./scripts/run_crm.sh $COMMON_ARGS 
    fi
done
