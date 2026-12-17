variable "region" {
  type    = string
  default = "ap-southeast-2"
}

variable "project_name" {
  type    = string
  default = "research-paper-rag"
}

variable "instance_type" {
  description = "No local models are loaded, so a small instance is enough (Qdrant + Redis + API)."
  type        = string
  default     = "t3.small"
}

variable "root_volume_gb" {
  type    = number
  default = 30
}

variable "ssh_cidr" {
  description = "CIDR allowed to SSH, e.g. 203.0.113.4/32. Use empty string to disable SSH."
  type        = string
  default     = ""
}

variable "ssh_public_key" {
  description = "Public key contents for SSH access (optional)."
  type        = string
  default     = ""
}

variable "repo_url" {
  description = "HTTPS git URL the VM clones (must be reachable without credentials)."
  type        = string
}

variable "repo_branch" {
  type    = string
  default = "main"
}

variable "app_secrets" {
  description = "Env vars written to the VM's .env, stored as SSM SecureStrings. Must include OPENAI_API_KEY."
  type        = map(string)
  sensitive   = true
}

variable "openai_llm_model" {
  type    = string
  default = "gpt-5.6-luna"
}

variable "domain" {
  description = "Public hostname that points at the Elastic IP; Caddy gets a Let's Encrypt certificate for it."
  type        = string
  default     = "research-rag.duckdns.org"
}
