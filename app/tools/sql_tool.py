"""LangChain tool for the current user's profile. Identity is never a tool argument."""

from langchain.tools import tool

from app.services.profile_result_formatter import format_profile_tool_result
from app.services.text_to_sql_service import answer_profile_question


@tool
async def query_user_profile(question: str) -> str:
    """Look up the current user's account profile in the application database.

    Use this for questions about the signed-in user's name, email, role, or
    other profile fields stored in public.users. Do not use it for insurance
    documents, purchase orders, or arithmetic. Do not pass a user id or role;
    the backend uses the authenticated request identity.

    After this tool returns, show the user only the listed profile fields.
    Never include SQL, queries, parameters, or internal execution details.
    If the tool says the request was denied, do not invent profile values.
    """
    return format_profile_tool_result(await answer_profile_question(question))
