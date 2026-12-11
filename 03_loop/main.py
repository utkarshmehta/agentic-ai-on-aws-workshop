from strands import Agent

from campus_helpdesk import make_model
from campus_helpdesk.demo import configure_console_encoding, get_user_message
from campus_helpdesk.prompts import SYSTEM_PROMPT
from campus_helpdesk.tools import get_student_record, search_policies

configure_console_encoding()
message = get_user_message()
agent = Agent(
    model=make_model(),  # the brain
    system_prompt=SYSTEM_PROMPT,
    tools=[get_student_record, search_policies],  # the hands
    callback_handler=None,
)
print(f"\nFinal answer:\n{agent(message)}")
