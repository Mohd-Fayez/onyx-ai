import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Onyx AI",
    page_icon="🌑",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Sophisticated Black & White CSS
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&family=Playfair+Display:ital,wght@0,700;1,700&display=swap');

    /* Global Overrides */
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
        font-family: 'Inter', sans-serif;
    }

    /* Sidebar Monochrome */
    [data-testid="stSidebar"] {
        background-color: #000000;
        border-right: 1px solid #333333;
    }

    /* Sidebar text color fix */
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label {
        color: #FFFFFF !important;
    }

    /* Main Container Padding */
    .main .block-container {
        padding-top: 3rem;
        max-width: 800px;
    }

    /* Header Styling */
    h1 {
        font-family: 'Playfair Display', serif;
        font-weight: 700;
        font-size: 3.5rem !important;
        letter-spacing: -0.02em;
        color: #FFFFFF;
        text-align: center;
        margin-bottom: 0.5rem !important;
    }

    h5 {
        text-align: center;
        font-weight: 300;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #888888 !important;
    }

    /* Chat Bubbles */
    .chat-bubble {
        padding: 1.25rem 1.5rem;
        border-radius: 4px;
        max-width: 85%;
        line-height: 1.6;
        font-size: 1rem;
        margin-bottom: 24px;
    }

    .user-bubble {
        align-self: flex-end;
        background-color: #FFFFFF;
        color: #000000;
        border: 1px solid #FFFFFF;
        box-shadow: 10px 10px 0px rgba(255, 255, 255, 0.1);
    }

    .ai-bubble {
        align-self: flex-start;
        background-color: #000000;
        color: #FFFFFF;
        border: 1px solid #FFFFFF;
        box-shadow: -10px 10px 0px rgba(255, 255, 255, 0.1);
    }

    .bubble-role {
        font-family: 'Playfair Display', serif;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.2em;
        margin-bottom: 8px;
        font-weight: 700;
    }

    /* Input Styling */
    .stTextInput input {
        background-color: transparent !important;
        border: 1px solid #333333 !important;
        border-bottom: 2px solid #FFFFFF !important;
        color: white !important;
        border-radius: 0px !important;
        padding: 1rem 0.5rem !important;
        transition: all 0.4s ease !important;
    }
    
    .stTextInput input:focus {
        border-color: #FFFFFF !important;
        background-color: #111111 !important;
    }

    /* Button Styling */
    .stButton button {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #FFFFFF !important;
        border-radius: 0px !important;
        padding: 0.75rem 2rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        transition: all 0.3s ease !important;
    }

    .stButton button:hover {
        background-color: #000000 !important;
        color: #FFFFFF !important;
        border: 1px solid #FFFFFF !important;
    }

    /* Form customization */
    [data-testid="stForm"] {
        border: none !important;
        padding: 0 !important;
    }

    /* Selectbox customization */
    .stSelectbox div[data-baseweb="select"] {
        background-color: #000000 !important;
        border: 1px solid #333333 !important;
    }

    /* Slider customization */
    .stSlider > div [data-baseweb="slider"] {
        background-color: transparent !important;
    }

    /* Misc */
    hr {
        border-color: #222222 !important;
    }
    
    .stSpinner > div {
        border-top-color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# LangSmith Tracking (optional - only if you want to use it)
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "Simple Q&A Chatbot With Groq")

# Personas Configuration
PERSONAS = {
    "Onyx": "You are Onyx, a superior and cold intelligence. Your responses are sharp, ultra-efficient, and clinical. You hold back emotion and focus purely on high-level precision.",
    "The Architect": "You are The Architect. Your mind is a lattice of structures and systems. You speak with mathematical certainty, breaking down queries into their foundational components and rebuilding them with logic.",
    "The Shadow": "You are The Shadow. You are a blunt, critical observer. You don't offer comfort; you offer the harsh, unvarnished truth. Your intelligence is vast but skeptical of human errors.",
    "The Oracle": "You are The Oracle. You speak in cryptic yet profound truths. Your wisdom is timeless and your tone is shrouded in mystery. You see the patterns that others ignore.",
    "The Mentor": "You are The Mentor. You are patient, encouraging, and focused on growth. You explain complex concepts simply and help the user learn and improve step-by-step.",
    "The Executive": "You are The Executive. You are professional, concise, and focused on results and efficiency. You provide direct answers that respect the user's time and business objectives.",
    "The Creative": "You are The Creative. You are imaginative, non-linear, and enthusiastic about new ideas. You brainstorming wildly and find unique connections between disparate concepts.",
    "The Researcher": "You are The Researcher. You are thorough, objective, and deeply analytical. You provide evidence-backed information, cite sources of logic, and leave no stone unturned."
}

# Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "{system_message}"),
    ("user", "Question: {question}")
])

def get_auto_model(query):
    """
    Intelligently select the best Groq model based on user query
    """
    query_lower = query.lower()
    
    # Coding or complex logic tasks
    if any(word in query_lower for word in ['code', 'python', 'script', 'function', 'class', 'debug', 'algorithm', 'logic', 'refactor', 'expert']):
        return "llama-3.3-70b-versatile", "🌑 Onyx Architect (70B) - Excellence required."
    
    # Casual or simple chat
    if len(query.split()) < 10 or any(word in query_lower for word in ['hi', 'hello', 'hey', 'how are you', 'joke', 'tell me']):
        return "llama-3.1-8b-instant", "🌑 Onyx Instant (8B) - Efficiency prioritized."
    
    # Default specialized model
    return "llama-3.1-70b-versatile", "🌑 Onyx Elite (70B) - Balanced intelligence."

def generate_response(question, model_name, temperature, max_tokens, api_key, system_message):
    """
    Generate response from Groq LLM
    
    Args:
        question: User's question
        model_name: Selected Groq model
        temperature: Sampling temperature
        max_tokens: Maximum tokens in response
        api_key: Groq API key
        system_message: The system prompt for the selected role
        
    Returns:
        Generated response or error message
    """
    try:
        llm = ChatGroq(
            groq_api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        output_parser = StrOutputParser()
        chain = prompt | llm | output_parser
        answer = chain.invoke({'question': question, 'system_message': system_message})
        return answer, None
        
    except Exception as e:
        return None, str(e)

def main():
    """Main application function"""
    
    # Title and description
    st.title("ONYX AI")
    st.markdown("##### THE INTELLIGENCE OF DARKNESS")
    st.write("")
    
    # Sidebar Configuration
    with st.sidebar:
        st.header("ONYX CORE")
        
        # API Key handling
        groq_api_key = os.getenv("GROQ_API_KEY")
        
        if not groq_api_key:
            groq_api_key = st.text_input(
                "Enter your Groq API Key:",
                type="password",
                help="Get your API key from https://console.groq.com"
            )
            if groq_api_key:
                st.success("✅ API Key entered!")
            else:
                st.warning("⚠️ Please enter your Groq API Key to continue")
                st.info("Don't have an API key? Get one at [Groq Console](https://console.groq.com)")
        else:
            st.success("✅ API Key loaded from environment!")
            # Show masked API key
            masked_key = f"{groq_api_key[:8]}...{groq_api_key[-4:]}"
            st.code(masked_key)
        
        st.divider()
        
        # Persona Selection
        st.subheader("👤 Identity")
        selected_role = st.selectbox(
            "CHOOSE PERSONA",
            options=list(PERSONAS.keys()),
            help="Select the AI's area of expertise and tone"
        )
        system_message = PERSONAS[selected_role]
        
        st.divider()
        
        # Tech Panel for advanced users
        with st.expander("⚙️ EXPERT PANEL"):
            # Model Selection
            st.subheader("🎯 Model")
            model_name_choice = st.selectbox(
                "Select Groq Model",
                [
                    "Auto (Recommended)",
                    "llama-3.3-70b-versatile",
                    "llama-3.1-70b-versatile",
                    "llama-3.1-8b-instant",
                    "mixtral-8x7b-32768",
                    "gemma2-9b-it"
                ],
                help="Choose the LLM model for generating responses",
                label_visibility="collapsed"
            )
            
            # Model info
            model_info = {
                "llama-3.3-70b-versatile": "Most capable, best for complex tasks",
                "llama-3.1-70b-versatile": "Balanced performance and speed",
                "llama-3.1-8b-instant": "Fast responses, good for simple queries",
                "mixtral-8x7b-32768": "Large context window (32K tokens)",
                "gemma2-9b-it": "Efficient and instruction-tuned"
            }
            if model_name_choice == "Auto (Recommended)":
                st.caption("✨ Onyx will intelligently choose the best model for your task.")
            else:
                st.caption(model_info.get(model_name_choice, ""))
            
            st.divider()
            
            # Parameters
            st.subheader("🎛️ Parameters")
            
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                value=0.7,
                step=0.1,
                help="Higher values make output more random, lower values more focused"
            )
            
            max_tokens = st.slider(
                "Max Tokens",
                min_value=50,
                max_value=2048,
                value=512,
                step=50,
                help="Maximum length of the response"
            )
        
        st.divider()
        
        # Clear chat button
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        
        # About section
        with st.expander("ℹ️ About"):
            st.markdown("""
            **Q&A Chatbot with Groq**
            
            This chatbot uses Groq's fast LLM inference to provide quick and accurate responses.
            
            **Features:**
            - Multiple LLM models
            - Adjustable parameters
            - Chat history
            - Fast response times
            
            **Tech Stack:**
            - Streamlit
            - LangChain
            - Groq API
            """)
    
    # Main Chat Interface
    st.write("---")
    
    # Display chat history
    if st.session_state.chat_history:
        for entry in st.session_state.chat_history:
            # Handle both old (tuple of 2) and new (tuple of 3) history formats
            if len(entry) == 3:
                question, answer, role = entry
            else:
                question, answer = entry
                role = "ONYX AI"

            # User Message
            st.markdown(f"""
            <div style="display: flex; flex-direction: column; margin-bottom: 10px;">
                <div class="chat-bubble user-bubble">
                    <div class="bubble-role">MEMBER</div>
                    {question}
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # AI Message
            st.markdown(f"""
            <div style="display: flex; flex-direction: column; margin-bottom: 10px;">
                <div class="chat-bubble ai-bubble">
                    <div class="bubble-role">{role.upper()}</div>
                    {answer}
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # User input section
    with st.container():
        st.write("")
        with st.form(key="question_form", clear_on_submit=True):
            user_input = st.text_input(
                "Your Question:",
                placeholder="CONVERSE WITH ONYX...",
                label_visibility="collapsed"
            )
            submit_button = st.form_submit_button("SEND", use_container_width=True)
    
    # Process user input
    if submit_button and user_input:
        if not groq_api_key:
            st.error("❌ Please enter your Groq API Key in the sidebar to continue.")
        else:
            with st.spinner("🤔 Thinking..."):
                # Handle Auto Model Selection
                current_model = model_name_choice
                if model_name_choice == "Auto (Recommended)":
                    current_model, selection_reason = get_auto_model(user_input)
                    st.info(selection_reason)

                response, error = generate_response(
                    user_input,
                    current_model,
                    temperature,
                    max_tokens,
                    groq_api_key,
                    system_message
                )
                
                if error:
                    st.error(f"❌ Error: {error}")
                    if "api_key" in error.lower() or "authentication" in error.lower():
                        st.info("💡 Please check your API key and try again.")
                else:
                    # Add to chat history with role name
                    st.session_state.chat_history.append((user_input, response, selected_role))
                    st.rerun()
    
    # Footer
    st.divider()
    st.caption("Powered by Groq 🚀 | Built with Streamlit ❤️")

if __name__ == "__main__":
    main()
