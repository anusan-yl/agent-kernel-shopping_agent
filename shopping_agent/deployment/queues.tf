module "agent_queues" {
  source = "../../ak-deployment/ak-aws/serverless/modules/queues"

  prefix = var.prefix

  queue_config = {
    fifo_queue = true

    # Input queue
    input_queue_name                          = "input-queue"
    input_queue_visibility_timeout            = 120
    input_queue_max_receive_count             = 5
    input_queue_message_retention_seconds     = 3600
    input_queue_receive_wait_time_seconds     = 20
    input_queue_create_dlq                    = true
    input_queue_dlq_message_retention_seconds = 86400

    # Output queue
    output_queue_name                          = "output-queue"
    output_queue_visibility_timeout            = 120
    output_queue_max_receive_count             = 5
    output_queue_message_retention_seconds     = 3600
    output_queue_receive_wait_time_seconds     = 20
    output_queue_create_dlq                    = true
    output_queue_dlq_message_retention_seconds = 86400

    # FIFO configuration
    content_based_deduplication = true
    fifo_throughput_limit       = "perMessageGroupId"
    deduplication_scope         = "messageGroup"

    # Encryption
    sqs_managed_sse_enabled = true
  }

  tags = {
    Project     = "ShoppingAgent"
    Environment = "Development"
    ManagedBy   = "Terraform"
  }
}

output "input_queue_url" {
  value = module.agent_queues.input_queue_url
}

output "output_queue_url" {
  value = module.agent_queues.output_queue_url
}

output "input_queue_arn" {
  value = module.agent_queues.input_queue_arn
}

output "output_queue_arn" {
  value = module.agent_queues.output_queue_arn
}

output "input_dlq_url" {
  value = module.agent_queues.input_dlq_url
}

output "output_dlq_url" {
  value = module.agent_queues.output_dlq_url
}