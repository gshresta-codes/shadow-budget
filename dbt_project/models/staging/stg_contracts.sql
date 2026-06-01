WITH source AS (
    SELECT * FROM shadow_budget.raw_contracts
),

cleaned AS (
    SELECT
        reference_number,
        vendor_name,
        UPPER(TRIM(vendor_name))                    AS vendor_name_clean,
        vendor_postal_code,
        buyer_name,
        contract_date,
        contract_period_start,
        delivery_date,
        CAST(contract_value AS DECIMAL(20,2))       AS contract_value,
        CAST(original_value AS DECIMAL(20,2))       AS original_value,
        CAST(amendment_value AS DECIMAL(20,2))      AS amendment_value,
        solicitation_procedure,
        limited_tendering_reason,
        number_of_bids,
        award_criteria,
        owner_org_title,
        TRIM(SUBSTRING_INDEX(owner_org_title, '|', 1)) AS department_name_en,
        country_of_vendor,
        instrument_type,
        reporting_period,

        -- Derived columns
        CASE 
            WHEN amendment_value > 0 THEN 1 
            ELSE 0 
        END AS has_amendment,

        CASE
            WHEN contract_value > original_value THEN ROUND(contract_value - original_value, 2)
            ELSE 0
        END AS value_increase,

        DATEDIFF(delivery_date, contract_period_start) AS contract_duration_days

    FROM source
    WHERE contract_value IS NOT NULL
      AND contract_value != 0
      AND vendor_name IS NOT NULL
      AND contract_date IS NOT NULL
)

SELECT * FROM cleaned