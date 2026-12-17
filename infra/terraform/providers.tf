provider "aws" {
  region  = var.region
  profile = "personal"

  default_tags {
    tags = {
      Project = var.project_name
    }
  }
}
