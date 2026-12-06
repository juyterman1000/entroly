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
variable "phone_notification_channels" {
  description = "Verified Cloud Monitoring channels backed by an actual phone escalation, such as PagerDuty mobile/voice/SMS. Email alone does not satisfy on-call readiness."
  type        = list(string)
  validation {
    condition     = length(var.phone_notification_channels) > 0
    error_message = "Configure at least one phone escalation channel and test its delivery before launch."
  }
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
