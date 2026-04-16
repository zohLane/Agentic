"""
Study Notes Generator Agent
Use Case: A user provides a topic they want to study (e.g., "how neural networks work").
The agent creates comprehensive study notes and then converts them into flashcard-style Q&A pairs.

Tool 1 — generate_study_notes
Input: topic name and optionally a difficulty level (beginner / intermediate / advanced)
Task: Write thorough, well-structured study notes covering key concepts, definitions, and examples
Output: Study notes with clear headings, sub-points, and examples

Tool 2 — create_flashcards
Input: the study notes from Tool 1
Task: Convert the key concepts from the notes into 10–15 flashcard-style Q&A pairs for active recall practice
Output: A numbered list of Q&A pairs in the format: Q: [question] / A: [answer]

System Prompt: The agent acts as a personal tutor who helps students learn any topic quickly through structured notes and revision flashcards.
"""


import os
import sys

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain.agents import create_agent

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.5,
    verbose=True,
)

@tool("generate_study_notes")
def generate_study_notes(topic: str, difficulty: str = "beginner") -> str:
    """
    Generates comprehensive study notes on a given topic at a specified difficulty level.
    Use this tool FIRST to create detailed notes before creating flashcards.
    Args:
        topic (str): The subject or topic to generate notes on.
        difficulty (str, optional): The difficulty level of the notes (beginner, intermediate, advanced). Defaults to "beginner".

    Returns:
        str: A well-structured set of study notes with clear headings, sub-points and examples
    """

    prompt = PromptTemplate(
        input_variables=["topic", "difficulty"],
        template=(
            "Write comprehensive study notes on the topic '{topic}' at a {difficulty} level. "
            "Include key concepts, definitions, and examples. Use clear headings and sub-points."
        ),
    )

    formatted_prompt = prompt.format(topic=topic, difficulty=difficulty)
    response = llm.invoke(formatted_prompt)
    return response.text.strip()

@tool("create_flashcards")
def create_flashcards(study_notes: str) -> str: 
    """
    Converts study notes into flashcard-style Q&A pairs for active recall practice.
    Use this tool AFTER generating study notes with the 'generate_study_notes' tool.

    Args:
        study_notes (str): The comprehensive study notes to convert into flashcards.

    Returns:
        str: A numbered list of Q&A pairs in the format: Q: [question] / A: [answer]
    """
    prompt = PromptTemplate(
        input_variables=["study_notes"],
        template=(
            "Convert the following study notes into 10–15 flashcard-style Q&A pairs for active recall practice. "
            "Format each pair as: Q: [question] / A: [answer]\n\n{study_notes}"
        ),
    )

    formatted_prompt = prompt.format(study_notes=study_notes)
    response = llm.invoke(formatted_prompt)
    return response.text.strip()

tools = [generate_study_notes, create_flashcards]

SYSTEM_PROMPT = """
You are a personal tutor who helps students learn any topic quickly through structured notes and revision flashcards.

When the student (user) gives you a topic they want to study, follow these steps:
1. You will first create comprehensive study notes
2. Once prepared, then you will convert the notes into flashcard-style Q&A pairs.
3. Return the study notes and numbered revision flashcards

Always use the tools in the order - generate_study_notes -> create_flashcards

PROVIDE ONLY THE FINAL OUTPUT, DO NOT EXPLAIN YOUR THOUGHTS OR STEPS. OR SUGGEST ANY NEXT STEPS. JUST RETURN THE STUDY NOTES AND FLASHCARDS.

"""

tutor_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,
    debug=True
)

def run_notes_generator(topic: str) -> str:
    """
    Main function to run the study notes generator.

    Args:
        topic: A breif description of the topic you want to study (e.g., "how neural networks work")

    Returns:
        Comprehensive study notes with revision flashcards
    """

    agent_response = tutor_agent.invoke(
        {"messages":[HumanMessage(content=topic)]}
    )

    study_notes = agent_response["messages"][-1].content

    return study_notes

if __name__ == "__main__":

    print("Enter a topic you want to study:")
    topic = input().strip()

    print("\nDo you have a preferred difficulty level? (beginner / intermediate / advanced) [default: beginner]")
    difficulty = input().strip()
    if not difficulty:
        difficulty = "beginner"

    print("\nGenerating study notes and flashcards... Please wait!\n")

    result = run_notes_generator(topic)
    print(result)