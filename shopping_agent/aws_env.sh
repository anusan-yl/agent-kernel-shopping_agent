#!/bin/bash

export AWS_PROFILE=yaala
export AWS_DEFAULT_REGION=ap-southeast-1

export AK_EXECUTION__QUEUES__INPUT__URL="$(
  terraform -chdir=deployment output -raw input_queue_url
)"

export AK_EXECUTION__QUEUES__OUTPUT__URL="$(
  terraform -chdir=deployment output -raw output_queue_url
)"

export AK_EXECUTION__RESPONSE_STORE__DYNAMODB__TABLE_NAME="$(
  terraform -chdir=deployment output -raw response_table_name
)"

export AK_SESSION__DYNAMODB__TABLE_NAME="$(
  terraform -chdir=deployment output -raw session_table_name
)"

echo "Agent Kernel AWS environment configured"