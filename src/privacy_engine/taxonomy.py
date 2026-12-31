"""Semantic categories, separate from each application's treatment."""

# Append only. Model files bind to this exact order.
CATEGORIES = (
    "outside",
    "person",
    "organisation",
    "email",
    "phone",
    "address",
    "location",
    "postal_code",
    "national_id",
    "passport",
    "tax_id",
    "employee_id",
    "account_reference",
    "bank_account",
    "credit_card",
    "credential",
    "username",
    "network_address",
    "device",
    "url",
    "date_of_birth",
    "salary",
    "job",
    "health",
    "background",
    "age",
    "date",
    "time",
    "money",
    "currency",
    "transaction_date",
    "document_date",
    "invoice_amount",
    "attendance_time",
    "registration_id",
    "unknown_sensitive",
)
ROLES = (
    "other",
    "identity",
    "contact",
    "account",
    "access",
    "personal",
    "business",
    "event",
    "temporal",
    "payment",
)
ROLE_BY_KIND = {}
for role, names in {
    "identity": "person organisation national_id passport tax_id employee_id registration_id username",
    "contact": "phone email address location postal_code",
    "account": "account_reference bank_account credit_card",
    "access": "credential network_address device url",
    "personal": "date_of_birth age health background salary",
    "business": "job money currency",
    "event": "attendance_time",
    "temporal": "document_date transaction_date time date",
    "payment": "invoice_amount",
}.items():
    ROLE_BY_KIND.update((k, role) for k in names.split())


def role_of(k):
    return ROLE_BY_KIND.get(k, "other")
