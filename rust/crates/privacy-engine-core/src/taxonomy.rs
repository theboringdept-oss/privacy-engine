//! Canonical taxonomy matching `privacy_engine/taxonomy.py` exactly.

pub const CATEGORIES: [&str; 36] = [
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
];

pub const ROLES: [&str; 10] = [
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
];

pub const CAT_OUTSIDE: u8 = 0;
pub const CAT_PERSON: u8 = 1;
pub const CAT_ORGANISATION: u8 = 2;
pub const CAT_EMAIL: u8 = 3;
pub const CAT_PHONE: u8 = 4;
pub const CAT_ADDRESS: u8 = 5;
pub const CAT_LOCATION: u8 = 6;
pub const CAT_POSTAL_CODE: u8 = 7;
pub const CAT_NATIONAL_ID: u8 = 8;
pub const CAT_PASSPORT: u8 = 9;
pub const CAT_TAX_ID: u8 = 10;
pub const CAT_EMPLOYEE_ID: u8 = 11;
pub const CAT_ACCOUNT_REF: u8 = 12;
pub const CAT_BANK_ACCOUNT: u8 = 13;
pub const CAT_CREDIT_CARD: u8 = 14;
pub const CAT_CREDENTIAL: u8 = 15;
pub const CAT_USERNAME: u8 = 16;
pub const CAT_NETWORK_ADDR: u8 = 17;
pub const CAT_DEVICE: u8 = 18;
pub const CAT_URL: u8 = 19;
pub const CAT_DOB: u8 = 20;
pub const CAT_SALARY: u8 = 21;
pub const CAT_JOB: u8 = 22;
pub const CAT_HEALTH: u8 = 23;
pub const CAT_BACKGROUND: u8 = 24;
pub const CAT_AGE: u8 = 25;
pub const CAT_DATE: u8 = 26;
pub const CAT_TIME: u8 = 27;
pub const CAT_MONEY: u8 = 28;
pub const CAT_CURRENCY: u8 = 29;
pub const CAT_TXN_DATE: u8 = 30;
pub const CAT_DOC_DATE: u8 = 31;
pub const CAT_INVOICE_AMT: u8 = 32;
pub const CAT_ATTEND_TIME: u8 = 33;
pub const CAT_REG_ID: u8 = 34;
pub const CAT_UNKNOWN: u8 = 35;

pub const ORIGIN_FORM: u8 = 0;
pub const ORIGIN_CONTEXT: u8 = 1;
pub const ORIGIN_NEURAL: u8 = 2;
pub const ORIGIN_REGIONAL: u8 = 3;
pub const ORIGIN_REMEMBERED: u8 = 4;
pub const ORIGIN_UNCERTAIN: u8 = 5;

#[inline]
pub fn category_id(name: &str) -> Option<u8> {
    CATEGORIES.iter().position(|&c| c == name).map(|i| i as u8)
}

#[inline]
pub fn role_of_id(cat: u8) -> u8 {
    match cat {
        CAT_PERSON | CAT_ORGANISATION | CAT_NATIONAL_ID | CAT_PASSPORT | CAT_TAX_ID
        | CAT_EMPLOYEE_ID | CAT_REG_ID | CAT_USERNAME => 1, // identity
        CAT_PHONE | CAT_EMAIL | CAT_ADDRESS | CAT_LOCATION | CAT_POSTAL_CODE => 2, // contact
        CAT_ACCOUNT_REF | CAT_BANK_ACCOUNT | CAT_CREDIT_CARD => 3, // account
        CAT_CREDENTIAL | CAT_NETWORK_ADDR | CAT_DEVICE | CAT_URL => 4, // access
        CAT_DOB | CAT_AGE | CAT_HEALTH | CAT_BACKGROUND | CAT_SALARY => 5, // personal
        CAT_JOB | CAT_MONEY | CAT_CURRENCY => 6, // business
        CAT_ATTEND_TIME => 7, // event
        CAT_DOC_DATE | CAT_TXN_DATE | CAT_TIME | CAT_DATE => 8, // temporal
        CAT_INVOICE_AMT => 9, // payment
        _ => 0, // other
    }
}

#[inline]
pub fn origin_name(origin: u8) -> &'static str {
    match origin {
        ORIGIN_FORM => "form",
        ORIGIN_CONTEXT => "context",
        ORIGIN_NEURAL => "neural",
        ORIGIN_REGIONAL => "regional",
        ORIGIN_REMEMBERED => "remembered",
        ORIGIN_UNCERTAIN => "uncertain",
        _ => "extension",
    }
}

#[inline]
pub fn is_critical(cat: u8) -> bool {
    matches!(
        cat,
        CAT_NATIONAL_ID
            | CAT_PASSPORT
            | CAT_TAX_ID
            | CAT_EMPLOYEE_ID
            | CAT_BANK_ACCOUNT
            | CAT_CREDIT_CARD
            | CAT_CREDENTIAL
    )
}

#[inline]
pub fn is_llm_pseudonymise(cat: u8) -> bool {
    matches!(
        cat,
        CAT_PERSON
            | CAT_ORGANISATION
            | CAT_EMAIL
            | CAT_PHONE
            | CAT_USERNAME
            | CAT_ACCOUNT_REF
    )
}
