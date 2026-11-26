module "dynamodb_response_store" {
  source = "../../ak-deployment/ak-aws/common/modules/dynamodb"

  prefix     = "${var.prefix}-response-store"
  table_name = "ak-responses"

  hash_key = "request_id"

  attributes = [
    {
      name = "request_id"
      type = "S"
    },
    {
      name = "session_id"
      type = "S"
    }
  ]

  global_secondary_indexes = [
    {
      name            = "session_id-index"
      hash_key        = "session_id"
      range_key       = "request_id"
      projection_type = "ALL"
    }
  ]

  billing_mode = "PAY_PER_REQUEST"

  ttl_enabled        = true
  ttl_attribute_name = "expiry_time"

  point_in_time_recovery_enabled = false
  server_side_encryption_enabled = true
  deletion_protection_enabled    = false

  tags = {
    Project     = "ShoppingAgent"
    Environment = "Development"
    ManagedBy   = "Terraform"
  }
}

output "response_table_name" {
  value = module.dynamodb_response_store.table_name
}

output "response_table_arn" {
  value = module.dynamodb_response_store.table_arn
}