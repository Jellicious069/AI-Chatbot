import os
import json
import time
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
from google import genai
from google.genai import types

from rich.console import Console
from rich.markdown import Markdown
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from pypdf import PdfReader
from docx import Document


# ==========================================
# 1. INITIAL SETUP
# ==========================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env!")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"

HISTORY_FILE = "chat_history.json"
EXPORT_FOLDER = Path("exports")

MAX_DOCUMENT_CHARS = 50000
MAX_MESSAGE_LENGTH = 60000
MAX_RETRIES = 3

console = Console()


# ==========================================
# 2. AI PERSONALITIES
# ==========================================

personalities = {
    "1": {
        "name": "General Assistant",
        "instruction": "You are a friendly and helpful AI assistant."
    },
    "2": {
        "name": "Coding Assistant",
        "instruction": (
            "You are an expert programming assistant. "
            "Explain code clearly and provide practical examples."
        )
    },
    "3": {
        "name": "Study Tutor",
        "instruction": (
            "You are a patient teacher. Explain concepts "
            "step by step and test the student's understanding."
        )
    },
    "4": {
        "name": "Research Assistant",
        "instruction": (
            "You are a careful research assistant. "
            "Organize information clearly, distinguish facts "
            "from assumptions, and explain your reasoning."
        )
    }
}


# ==========================================
# 3. GLOBAL STATE
# ==========================================

chat_data = {"conversations": []}
active_conversation = None
selected = personalities["1"]
chat = None


# ==========================================
# 4. UTILITY FUNCTIONS
# ==========================================

def get_timestamp():

    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def generate_title(message):

    title = " ".join(message.split())

    if len(title) > 40:
        title = title[:37].rstrip() + "..."

    return title or "New Conversation"


def get_next_id():

    return max(
        (
            conversation["id"]
            for conversation in chat_data["conversations"]
        ),
        default=0
    ) + 1


def save_history():

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:

        json.dump(
            chat_data,
            file,
            indent=4,
            ensure_ascii=False
        )


def save_message(role, message):

    timestamp = get_timestamp()

    active_conversation["messages"].append({
        "role": role,
        "message": message,
        "timestamp": timestamp
    })

    active_conversation["updated_at"] = timestamp


# ==========================================
# 5. LOAD AND MIGRATE HISTORY
# ==========================================

def load_chat_data():

    try:

        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):

            data = {
                "conversations": [
                    {
                        "id": 1,
                        "title": "Previous Conversation",
                        "personality": "Previous Conversation",
                        "messages": data
                    }
                ]
            }

        if not isinstance(data, dict):
            raise ValueError("Invalid history format.")

        conversations = data.get("conversations")

        if not isinstance(conversations, list):
            raise ValueError("Conversation list is missing.")

        for conversation in conversations:

            conversation.setdefault("messages", [])
            conversation.setdefault(
                "personality",
                "General Assistant"
            )

            if "title" not in conversation:

                first_message = next(
                    (
                        message["message"]
                        for message in conversation["messages"]
                        if message["role"] == "user"
                    ),
                    "Untitled Conversation"
                )

                conversation["title"] = generate_title(
                    first_message
                )

            first_time = (
                conversation["messages"][0].get("timestamp")
                if conversation["messages"]
                else get_timestamp()
            )

            last_time = (
                conversation["messages"][-1].get("timestamp")
                if conversation["messages"]
                else first_time
            )

            conversation.setdefault("created_at", first_time)
            conversation.setdefault("updated_at", last_time)

        return data

    except FileNotFoundError:

        return {"conversations": []}


# ==========================================
# 6. GEMINI CHAT MANAGEMENT
# ==========================================

def create_chat(personality_instruction=None, history=None):

    if personality_instruction is None:
        personality_instruction = selected["instruction"]

    config = types.GenerateContentConfig(
        system_instruction=personality_instruction
    )

    gemini_history = []

    if history:

        for message in history:

            role = (
                "user"
                if message["role"] == "user"
                else "model"
            )

            gemini_history.append(
                types.Content(
                    role=role,
                    parts=[
                        types.Part.from_text(
                            text=message["message"]
                        )
                    ]
                )
            )

    return client.chats.create(
        model=MODEL,
        config=config,
        history=gemini_history
    )


def restore_active_chat():

    global chat

    chat = create_chat(
        personality_instruction=selected["instruction"],
        history=active_conversation["messages"]
    )


# ==========================================
# 7. CONVERSATION MANAGEMENT
# ==========================================

def create_new_conversation():

    conversation = {
        "id": get_next_id(),
        "title": "New Conversation",
        "personality": selected["name"],
        "created_at": get_timestamp(),
        "updated_at": get_timestamp(),
        "messages": []
    }

    chat_data["conversations"].append(conversation)

    return conversation


def switch_conversation(conversation):

    global active_conversation, selected

    active_conversation = conversation

    selected = next(
        (
            personality
            for personality in personalities.values()
            if personality["name"] == conversation["personality"]
        ),
        personalities["1"]
    )

    restore_active_chat()


def display_active_conversation():

    console.print(
        Panel(
            f"[bold]{active_conversation['title']}[/bold]\n"
            f"Conversation ID: {active_conversation['id']}\n"
            f"Personality: {selected['name']}",
            title="Active Conversation"
        )
    )


# ==========================================
# 8. CONVERSATION SEARCH
# ==========================================

def search_conversations():

    keyword = input(
        "Enter title or message keyword: "
    ).strip().lower()

    if not keyword:

        console.print("[yellow]Search cannot be empty.[/yellow]")
        return

    results = []

    for conversation in chat_data["conversations"]:

        title_match = keyword in conversation["title"].lower()

        message_match = any(
            keyword in message["message"].lower()
            for message in conversation["messages"]
        )

        if title_match or message_match:
            results.append(conversation)

    if not results:

        console.print("[yellow]No matching conversations found.[/yellow]")
        return

    table = Table(title="Search Results")

    table.add_column("ID")
    table.add_column("Title")
    table.add_column("Personality")
    table.add_column("Messages")

    for conversation in results:

        table.add_row(
            str(conversation["id"]),
            conversation["title"],
            conversation["personality"],
            str(len(conversation["messages"]))
        )

    console.print(table)


# ==========================================
# 9. EXPORT CONVERSATIONS
# ==========================================

def export_conversation():

    if not active_conversation["messages"]:

        console.print("[yellow]Nothing to export.[/yellow]")
        return

    EXPORT_FOLDER.mkdir(exist_ok=True)

    print("\n1. Export as TXT")
    print("2. Export as JSON")

    choice = input("Choose format: ").strip()

    conversation_id = active_conversation["id"]

    filename = f"conversation_{conversation_id}"

    if choice == "1":

        path = EXPORT_FOLDER / f"{filename}.txt"

        with open(path, "w", encoding="utf-8") as file:

            file.write(f"Title: {active_conversation['title']}\n")
            file.write(f"Personality: {active_conversation['personality']}\n")
            file.write("=" * 50 + "\n\n")

            for message in active_conversation["messages"]:

                file.write(
                    f"{message['role'].upper()}:\n"
                    f"{message['message']}\n\n"
                )

        console.print(f"[green]Exported to {path}[/green]")

    elif choice == "2":

        path = EXPORT_FOLDER / f"{filename}.json"

        with open(path, "w", encoding="utf-8") as file:

            json.dump(
                active_conversation,
                file,
                indent=4,
                ensure_ascii=False
            )

        console.print(f"[green]Exported to {path}[/green]")

    else:

        console.print("[yellow]Invalid export option.[/yellow]")


# ==========================================
# 10. CHAT STATISTICS
# ==========================================

def show_statistics():

    conversations = chat_data["conversations"]

    total_messages = sum(
        len(conversation["messages"])
        for conversation in conversations
    )

    user_messages = sum(
        1
        for conversation in conversations
        for message in conversation["messages"]
        if message["role"] == "user"
    )

    assistant_messages = sum(
        1
        for conversation in conversations
        for message in conversation["messages"]
        if message["role"] == "assistant"
    )

    table = Table(title="Chatbot Statistics")

    table.add_column("Metric")
    table.add_column("Value")

    table.add_row("Total conversations", str(len(conversations)))
    table.add_row("Total messages", str(total_messages))
    table.add_row("User messages", str(user_messages))
    table.add_row("Assistant messages", str(assistant_messages))
    table.add_row("Active conversation", str(active_conversation["id"]))
    table.add_row("Active personality", selected["name"])

    console.print(table)


# ==========================================
# 11. PERSONALITY SWITCHING
# ==========================================

def change_personality():

    global selected

    print("\nAvailable personalities:")

    for key, personality in personalities.items():

        print(f"{key}. {personality['name']}")

    choice = input("\nChoose personality: ").strip()

    if choice not in personalities:

        console.print("[yellow]Invalid personality.[/yellow]")
        return

    selected = personalities[choice]

    active_conversation["personality"] = selected["name"]

    # Rebuild context using the new system instruction
    restore_active_chat()

    save_history()

    console.print(
        f"\n[green]Personality changed to {selected['name']}![/green]\n"
    )


# ==========================================
# 12. DOCUMENT TEXT EXTRACTION
# ==========================================

def extract_document_text(path):

    extension = path.suffix.lower()

    if extension in [".txt", ".md"]:

        return path.read_text(encoding="utf-8")

    elif extension == ".pdf":

        reader = PdfReader(str(path))

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif extension == ".docx":

        document = Document(str(path))

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
        ]

        return "\n".join(paragraphs)

    else:

        raise ValueError(
            "Supported formats: TXT, MD, PDF and DOCX."
        )


# ==========================================
# 13. DOCUMENT UPLOAD
# ==========================================

def attach_document():

    file_path = input(
        "Enter document path: "
    ).strip().strip('"')

    if not file_path:

        console.print("[yellow]No file path provided.[/yellow]")
        return

    path = Path(file_path).expanduser()

    if not path.is_file():

        console.print("[red]File not found.[/red]")
        return

    allowed_extensions = [".txt", ".md", ".pdf", ".docx"]

    if path.suffix.lower() not in allowed_extensions:

        console.print("[red]Unsupported file format.[/red]")
        return

    try:

        document_text = extract_document_text(path)

        if not document_text.strip():

            console.print(
                "[yellow]No readable text was found in this document.[/yellow]"
            )
            return

        if len(document_text) > MAX_DOCUMENT_CHARS:

            console.print(
                "[yellow]Document is too large for this version.[/yellow]"
            )

            console.print(
                f"Maximum extracted text: {MAX_DOCUMENT_CHARS} characters."
            )

            return

        prompt = (
            f"DOCUMENT ATTACHED: {path.name}\n\n"
            "Use the following document as reference material. "
            "Answer questions based on its contents and clearly "
            "mention when the document does not provide an answer.\n\n"
            f"DOCUMENT CONTENT:\n{document_text}\n\n"
            "Please confirm that you have received the document."
        )

        console.print(
            f"\n[cyan]Reading {path.name}...[/cyan]"
        )

        send_to_gemini(prompt, document_title=path.name)

    except Exception as error:

        console.print(
            f"[red]Document processing failed: {error}[/red]"
        )


# ==========================================
# 14. STREAMING GEMINI RESPONSES
# ==========================================

def stream_response(user_message):

    global chat

    for attempt in range(MAX_RETRIES):

        response_text = ""

        try:

            with Live(
                Markdown(""),
                console=console,
                refresh_per_second=8
            ) as live:

                for chunk in chat.send_message_stream(user_message):

                    if chunk.text:

                        response_text += chunk.text

                        live.update(
                            Markdown(response_text)
                        )

            if not response_text.strip():

                raise ValueError("Gemini returned an empty response.")

            return response_text

        except KeyboardInterrupt:

            raise

        except Exception:

            if response_text:

                # Avoid automatically repeating a request
                # after a partial response has already arrived.
                raise

            # Reconstruct the chat before retrying
            chat = create_chat(
                personality_instruction=selected["instruction"],
                history=active_conversation["messages"]
            )

            if attempt == MAX_RETRIES - 1:

                raise

            wait_time = 2 ** attempt

            console.print(
                f"[yellow]Request failed. Retrying in {wait_time} seconds...[/yellow]"
            )

            time.sleep(wait_time)

    raise RuntimeError("Unable to obtain a Gemini response.")


# ==========================================
# 15. SEND MESSAGE
# ==========================================

def send_to_gemini(user_message, document_title=None):

    if len(user_message) > MAX_MESSAGE_LENGTH:

        console.print(
            "[yellow]Message is too long for this version.[/yellow]"
        )

        return

    try:

        # Generate a title from the first message
        if not any(
            message["role"] == "user"
            for message in active_conversation["messages"]
        ):

            if document_title:

                active_conversation["title"] = generate_title(
                    f"Document: {document_title}"
                )

            else:

                active_conversation["title"] = generate_title(
                    user_message
                )

        console.print("\n[bold cyan]Gemini:[/bold cyan]\n")

        response_text = stream_response(user_message)

        # Save only after a complete successful response
        save_message("user", user_message)

        save_message("assistant", response_text)

        save_history()

        console.print()

    except KeyboardInterrupt:

        console.print(
            "\n[yellow]Response interrupted. "
            "The incomplete exchange was not saved.[/yellow]\n"
        )

        try:
            restore_active_chat()
        except Exception:
            console.print("[red]Could not restore chat session.[/red]")

    except Exception as error:

        console.print(
            f"\n[red]Gemini request failed: {error}[/red]\n"
        )

        try:
            restore_active_chat()
        except Exception as recovery_error:

            console.print(
                f"[red]Session recovery failed: {recovery_error}[/red]"
            )


# ==========================================
# 16. HELP MENU
# ==========================================

def show_help():

    table = Table(title="Available Chatbot Commands")

    table.add_column("Command")
    table.add_column("Description")

    commands = [
        ("/new", "Create a new conversation"),
        ("/history", "Display saved conversations"),
        ("/switch", "Switch to another conversation"),
        ("/search", "Search conversation titles and messages"),
        ("/rename", "Rename the active conversation"),
        ("/delete", "Delete a conversation"),
        ("/clear", "Clear active conversation messages"),
        ("/export", "Export the active conversation"),
        ("/stats", "View chatbot statistics"),
        ("/personality", "Change active AI personality"),
        ("/attach", "Attach a TXT, MD, PDF or DOCX document"),
        ("/help", "Show this help menu"),
        ("exit", "Exit the chatbot")
    ]

    for command, description in commands:

        table.add_row(command, description)

    console.print(table)


# ==========================================
# 17. INITIALIZE CHATBOT
# ==========================================

chat_data = load_chat_data()

# Remove old empty conversations
chat_data["conversations"] = [
    conversation
    for conversation in chat_data["conversations"]
    if conversation["messages"]
]

if chat_data["conversations"]:

    active_conversation = max(
        chat_data["conversations"],
        key=lambda conversation: conversation["id"]
    )

    selected = next(
        (
            personality
            for personality in personalities.values()
            if personality["name"] == active_conversation["personality"]
        ),
        personalities["1"]
    )

    restore_active_chat()

    console.print(
        f"\n[green]Resumed Conversation {active_conversation['id']}![/green]"
    )

else:

    print("\nChoose your AI personality:")

    for key, personality in personalities.items():

        print(f"{key}. {personality['name']}")

    choice = input("\nEnter your choice: ").strip()

    if choice not in personalities:
        choice = "1"

    selected = personalities[choice]

    active_conversation = create_new_conversation()

    restore_active_chat()


save_history()

display_active_conversation()


# ==========================================
# 18. MAIN APPLICATION LOOP
# ==========================================

console.print(
    "[dim]Type /help to see all available commands.[/dim]\n"
)

try:

    while True:

        try:

            user_message = console.input("[bold cyan]You:[/bold cyan] ").strip()

        except KeyboardInterrupt:

            console.print(
                "\n[yellow]Use 'exit' to close the chatbot safely.[/yellow]\n"
            )

            continue

        if not user_message:

            console.print("[yellow]Please enter a message.[/yellow]")
            continue

        command = user_message.lower()


        # EXIT

        if command == "exit":

            save_history()

            console.print(
                "\n[green]Chatbot: Goodbye![/green]"
            )

            break


        # HELP

        elif command == "/help":

            show_help()


        # NEW CONVERSATION

        elif command == "/new":

            if not active_conversation["messages"]:

                console.print(
                    "[yellow]Current conversation is already empty.[/yellow]"
                )

                continue

            active_conversation = create_new_conversation()

            restore_active_chat()

            save_history()

            display_active_conversation()


        # HISTORY

        elif command == "/history":

            table = Table(title="Saved Conversations")

            table.add_column("ID")
            table.add_column("Title")
            table.add_column("Personality")
            table.add_column("Messages")

            for conversation in chat_data["conversations"]:

                table.add_row(
                    str(conversation["id"]),
                    conversation["title"],
                    conversation["personality"],
                    str(len(conversation["messages"]))
                )

            console.print(table)


        # SWITCH

        elif command == "/switch":

            try:

                conversation_id = int(
                    input("Enter conversation ID: ")
                )

                target = next(
                    (
                        conversation
                        for conversation in chat_data["conversations"]
                        if conversation["id"] == conversation_id
                    ),
                    None
                )

                if target is None:

                    console.print("[yellow]Conversation not found.[/yellow]")

                else:

                    switch_conversation(target)

                    display_active_conversation()

            except ValueError:

                console.print("[yellow]Invalid conversation ID.[/yellow]")


        # SEARCH

        elif command == "/search":

            search_conversations()


        # RENAME

        elif command == "/rename":

            new_title = input("Enter new title: ").strip()

            if not new_title:

                console.print("[yellow]Title cannot be empty.[/yellow]")

            else:

                active_conversation["title"] = new_title[:60]

                save_history()

                console.print("[green]Conversation renamed.[/green]")


        # CLEAR

        elif command == "/clear":

            confirmation = input(
                "Clear all messages in this conversation? (yes/no): "
            ).strip().lower()

            if confirmation == "yes":

                active_conversation["messages"] = []

                active_conversation["title"] = "New Conversation"

                active_conversation["updated_at"] = get_timestamp()

                restore_active_chat()

                save_history()

                console.print("[green]Conversation cleared.[/green]")

            else:

                console.print("[yellow]Cancelled.[/yellow]")


        # DELETE

        elif command == "/delete":

            try:

                conversation_id = int(
                    input("Enter conversation ID to delete: ")
                )

                target = next(
                    (
                        conversation
                        for conversation in chat_data["conversations"]
                        if conversation["id"] == conversation_id
                    ),
                    None
                )

                if target is None:

                    console.print("[yellow]Conversation not found.[/yellow]")
                    continue

                confirmation = input(
                    f"Delete '{target['title']}'? (yes/no): "
                ).strip().lower()

                if confirmation != "yes":

                    console.print("[yellow]Deletion cancelled.[/yellow]")
                    continue

                was_active = (
                    target["id"] == active_conversation["id"]
                )

                chat_data["conversations"].remove(target)

                if was_active:

                    if chat_data["conversations"]:

                        latest = max(
                            chat_data["conversations"],
                            key=lambda conversation: conversation["id"]
                        )

                        switch_conversation(latest)

                    else:

                        selected = personalities["1"]

                        active_conversation = create_new_conversation()

                        restore_active_chat()

                save_history()

                console.print("[green]Conversation deleted.[/green]")

                display_active_conversation()

            except ValueError:

                console.print("[yellow]Invalid conversation ID.[/yellow]")


        # EXPORT

        elif command == "/export":

            export_conversation()


        # STATISTICS

        elif command == "/stats":

            show_statistics()


        # PERSONALITY SWITCHING

        elif command == "/personality":

            change_personality()


        # DOCUMENT UPLOAD

        elif command == "/attach":

            attach_document()


        # NORMAL CHAT

        else:

            send_to_gemini(user_message)


except KeyboardInterrupt:

    console.print("\n[yellow]Shutting down chatbot...[/yellow]")

finally:

    save_history()

    console.print("[green]Chat history saved.[/green]")