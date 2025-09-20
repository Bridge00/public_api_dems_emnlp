#!/bin/bash
#set -x 
# AGENT_MODEL=$1 #-2024-08-06
# AGENT_MODEL=claude-3-5-sonnet-20240620
# AGENT_MODEL=llama3.1-405b-instruct


#all
#top_issue_identification

# RESULT_DIR=results_natural_1002


# AGENT_STRATEGY=react
AGENT_STRATEGY=tool_call

# LITELLM_PROVIDER=together_ai
# LITELLM_PROVIDER=bedrock
# LITELLM_PROVIDER=openai
# LITELLM_PROVIDER=vertex_ai

EVAL_MODE=aided
LOG_DIR=logs_natural_1002

mkdir -p $LOG_DIR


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
        --only_online_raw_dems)
            ONLINE_DEMS="--only_online_raw_dems"
            echo "ONLINE_DEMS flag will be included"
            shift  # Move past this argument
            ;;
        --online_dems_from_raw_dems)
            ONLINE_DEMS_FROM_RAW_DEMS="--online_dems_from_raw_dems"
            echo "ONLINE_DEMS_FROM_RAW_DEMS flag will be included"
            shift  # Move past this argument
            ;;
        --seed_of_gen_doc)
            if [[ -n "$2" && "$2" =~ ^[0-9]+$ ]]; then
                SEED="--seed_of_gen_doc $2"
                echo "Seed value will be set to: $SEED"
                shift  # Move past the seed argument
            else
                SEED=0
            
            fi
            shift  # Move past this argument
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

if [[ "$MODEL_NAME_VALUE" == "mistral" || "$MODEL_NAME_VALUE" == "llama" ]]; then
    LITELLM_PROVIDER="together_ai"
else
    LITELLM_PROVIDER="openai"
fi

echo "Provider is $LITELLM_PROVIDER"

python3 scripts/run_crmarena.py $RAW_DEMS_FLAG $MODEL_AGENT $MODEL_OF_GEN_DOC $ND_FLAG $USE_VAL_FLAG $INIT_GEN_W_ONLINE $UPDATE_DOC $ONLINE_DEMS $ONLINE_DEMS_FROM_RAW_DEMS $USE_GT_DOC  $include_examples_in_gt_doc $attach_dems_to_gen_doc $attach_lessons --agent_eval_mode "$EVAL_MODE" --log_dir "$RESULT_DIR" --agent_strategy "$AGENT_STRATEGY" $SEED --llm_provider "$LITELLM_PROVIDER" 
    #> ${LOG_DIR}/run_${AGENT_MODEL}_${AGENT_STRATEGY}_${TASK_CATEGORY}_${EVAL_MODE}.log 
    #2>&1 &

## MODELS
# claude-3-5-sonnet-20240620
# claude-3-opus-20240229
# gpt-4o-2024-08-06
# gpt-3.5-turbo-0125
# llama3.1-8b-instruct
# llama3.1-70b-instruct
# llama3.1-405b-instruct
# mixtral_8x22b_instruct


## TASKS
# policy_violation_identification
# monthly_trend_analysis
# top_issue_identification
# named_entity_disambiguation
# best_region_identification
# handle_time
# knowledge_qa
# transfer_count
# case_routing

## PROVIDER
# bedrock
# openai
# together_ai
# vertex_ai

## AGENT_STRATEGY
# act
# react
# tool_call
# tool_call_flex