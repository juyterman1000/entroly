variable "project_id" {
  type = string
}
variable "region" {
  type    = string
  default = "us-central1"
}
variable "admin_cidr" {
  description = "Operator public IPv4 /32 allowed to reach the Kubernetes API."
  type        = string
  validation {
    condition     = can(cidrhost(var.admin_cidr, 0)) && endswith(var.admin_cidr, "/32")
    error_message = "Use your current public IPv4 address with a /32 suffix."
  }
}
variable "domain" {
  type = string
}
variable "notification_channels" {
  description = "Existing, verified Cloud Monitoring notification channel resource names."
  type        = list(string)
  validation {
    condition     = length(var.notification_channels) > 0
    error_message = "At least one real notification channel is required."
  }
}
variable "launch_enabled" {
  description = "Enable only after DNS, certificate, deployment and alert delivery checks pass."
  type        = bool
  default     = false
}
variable "github_repository" {
  type    = string
  default = "juyterman1000/entroly"
}
variable "billing_account" {
  description = "Optional billing account ID for budget alerts; alerts do not cap spending."
  type        = string
  default     = ""
}
variable "monthly_budget_usd" {
  type    = number
  default = 100
}
