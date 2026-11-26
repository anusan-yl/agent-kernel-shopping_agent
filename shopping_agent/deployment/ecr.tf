module "agent_runner_ecr" {

  source = "../../ak-deployment/ak-aws/common/modules/ecr"

  region               = var.region
  prefix               = "${var.prefix}-agent-runner"
  product_display_name = "Shopping Agent Runner"
  is_production        = false

  source_path = "../dist/agent_runner"
}

output "agent_runner_image_uri" {
  description = "Shopping Agent Runner ECR image URI"
  value       = module.agent_runner_ecr.docker_image_uri
}