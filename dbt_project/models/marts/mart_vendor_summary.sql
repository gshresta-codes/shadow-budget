WITH base AS (
    SELECT * FROM {{ ref('stg_contracts') }}
),

vendor_summary AS (
    SELECT
        vendor_name_clean,
        country_of_vendor,
        COUNT(*)                                        AS total_contracts,
        ROUND(SUM(contract_value), 2)                  AS total_spend,
        ROUND(AVG(contract_value), 2)                  AS avg_contract_value,
        ROUND(MAX(contract_value), 2)                  AS max_contract_value,
        SUM(has_amendment)                             AS total_amendments,
        ROUND(SUM(amendment_value), 2)                 AS total_amendment_value,
        COUNT(DISTINCT department_name_en)             AS departments_served,
        ROUND(AVG(contract_duration_days), 0)          AS avg_contract_duration_days,

        -- Amendment rate: what % of contracts were amended
        ROUND(SUM(has_amendment) / COUNT(*) * 100, 2) AS amendment_rate_pct

    FROM base
    GROUP BY vendor_name_clean, country_of_vendor
)

SELECT * FROM vendor_summary
ORDER BY total_spend DESC