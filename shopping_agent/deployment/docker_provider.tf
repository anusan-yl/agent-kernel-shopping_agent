data "aws_caller_identity" "ecr_current" {}

data "aws_ecr_authorization_token" "ecr_token" {}

provider "docker" {

  registry_auth {

    address = format(
      "%s.dkr.ecr.%s.amazonaws.com",
      data.aws_caller_identity.ecr_current.account_id,
      var.region
    )

    username = data.aws_ecr_authorization_token.ecr_token.user_name

    password = data.aws_ecr_authorization_token.ecr_token.password
  }
}