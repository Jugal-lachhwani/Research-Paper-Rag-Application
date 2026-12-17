locals {
  all_secrets = merge(var.app_secrets, { OPENAI_LLM_MODEL = var.openai_llm_model, DOMAIN = var.domain })
}

resource "aws_ssm_parameter" "env" {
  for_each = nonsensitive(toset(keys(local.all_secrets)))

  name  = "/${var.project_name}/env/${each.key}"
  type  = "SecureString"
  value = local.all_secrets[each.key]
}

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "vm" {
  name_prefix        = "${var.project_name}-"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

data "aws_iam_policy_document" "read_env" {
  statement {
    actions   = ["ssm:GetParametersByPath"]
    resources = ["arn:aws:ssm:${var.region}:*:parameter/${var.project_name}/env"]
  }
  statement {
    actions   = ["ssm:GetParameter"]
    resources = ["arn:aws:ssm:${var.region}:*:parameter/${var.project_name}/env/*"]
  }
}

resource "aws_iam_role_policy" "read_env" {
  role   = aws_iam_role.vm.id
  policy = data.aws_iam_policy_document.read_env.json
}

resource "aws_iam_instance_profile" "vm" {
  name_prefix = "${var.project_name}-"
  role        = aws_iam_role.vm.name
}
