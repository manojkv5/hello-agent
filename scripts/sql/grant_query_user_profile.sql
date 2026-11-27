INSERT INTO role_tool_permissions (role, tool_name, source)
SELECT v.role, v.tool_name, v.source
FROM (
    VALUES
        ('EMPLOYEE', 'query_user_profile', 'LOCAL'),
        ('APPROVER', 'query_user_profile', 'LOCAL')
) AS v(role, tool_name, source)
WHERE NOT EXISTS (
    SELECT 1
    FROM role_tool_permissions p
    WHERE p.role = v.role
      AND p.tool_name = v.tool_name
);
