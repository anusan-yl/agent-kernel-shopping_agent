module "serverless_agents" {

  source = "../../ak-deployment/ak-aws/serverless"

  providers = {
    aws    = aws
    docker = docker
  }

  prefix               = "shopping-agent-lambda-dev"
  region               = "ap-southeast-1"
  product_display_name = "Shopping Agent Serverless"

  is_production = false
  module_type   = "python"

  queue_mode         = true
  execution_mode     = "rest_async"
  message_type       = "complete"
  enable_api_gateway = true

  create_dynamodb_memory_table   = true
  create_dynamodb_response_store = true

  create_redis_cluster        = false
  create_redis_response_store = false

  create_valkey_cluster        = false
  create_valkey_response_store = false

  ssm_enabled = true

  api_version    = "v1"
  api_base_path  = "api"
  agent_endpoint = "chat"

  request_handler = {
    function_name = "request-handler"
    handler_path  = "lambda_request_handler.handler"

    package_type = "S3Zip"

    lambda_package_s3 = {
      bucket     = var.package_bucket
      key        = "lambda/request_handler.zip"
      version_id = var.request_handler_version_id
    }

    memory_size = 512
    timeout     = 30

    cloudwatch_logs_retention_in_days = 7
  }

  agent_runner = {
    function_name = "agent-runner"
    handler_path  = "lambda_agent_runner.handler"

    package_type  = "Image"
    ecr_image_uri = var.agent_runner_image_uri

    memory_size = 1024
    timeout     = 120

    cloudwatch_logs_retention_in_days = 7
  }

  response_handler = {
    function_name = "response-handler"
    handler_path  = "lambda_response_handler.handler"

    package_type = "S3Zip"

    lambda_package_s3 = {
      bucket     = var.package_bucket
      key        = "lambda/response_handler.zip"
      version_id = var.response_handler_version_id
    }

    memory_size = 512
    timeout     = 30

    cloudwatch_logs_retention_in_days = 7
  }
  queue_config = {
    fifo_queue                  = true
    content_based_deduplication = true

    input_queue_visibility_timeout = 720
    input_queue_max_receive_count  = 5

    input_queue_create_dlq                    = true
    input_queue_message_retention_seconds     = 3600
    input_queue_dlq_message_retention_seconds = 86400

    output_queue_visibility_timeout = 180
    output_queue_max_receive_count  = 5

    output_queue_create_dlq                    = true
    output_queue_message_retention_seconds     = 3600
    output_queue_dlq_message_retention_seconds = 86400

    batch_size                         = 1
    maximum_batching_window_in_seconds = 0
  }

  tags = {
    Project     = "ShoppingAgent"
    Environment = "Development"
    ManagedBy   = "Terraform"
  }

  authorizer = {
    description           = "Shopping Agent API Authorizer"
    function_name         = "gtwy-auth"
    handler_path          = "lambda_authorizer.handler"
    package_path          = "${path.module}/../dist/authorizer.zip"
    package_type          = "LocalZip"
    result_ttl_in_seconds = 0

    timeout     = 30
    memory_size = 256
  }
}