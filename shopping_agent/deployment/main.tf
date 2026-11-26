terraform {
  required_providers {
    aws = {
      source = "hashicorp/aws"
    }
    docker = {
  source  = "kreuzwerker/docker"
  version = "3.6.2"
}
  }
}

provider "aws" {
  region = var.region
}

# S3 Infrastructure
module "s3" {
  source = "../../ak-deployment/ak-aws/common/modules/s3"

  prefix               = var.prefix
  region               = var.region
  product_display_name = var.product_display_name
  is_production        = false
  enable_versioning    = true

  s3_bucket_tags = {
    Project     = "ShoppingAgent"
    Environment = "Development"
    ManagedBy   = "Terraform"
  }
}

# DynamoDB Session Storage
module "dynamodb_session" {
  source = "../../ak-deployment/ak-aws/common/modules/dynamodb"

  prefix     = var.prefix
  table_name = "sessions"

  hash_key  = "session_id"
  range_key = "key"

  attributes = [
    {
      name = "session_id"
      type = "S"
    },
    {
      name = "key"
      type = "S"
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

output "session_table_name" {
  value = module.dynamodb_session.table_name
}

output "session_table_arn" {
  value = module.dynamodb_session.table_arn
}