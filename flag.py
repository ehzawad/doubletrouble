def is_yes(user_input):
    # Define the list of words indicating 'yes'
    yes_list = ["ইয়েস", "জি", "হ্যা", "হা", "হ্যাঁ", "হ্যাম", "ইয়াপ", "হুঁ", "এটা", "হ্াঁ"]
    
    # Process user input: strip whitespace, convert to lowercase, and split into words
    user_input_lower = user_input.strip().lower().split()
    
    # Check if any word in yes_list is in the user input
    if any(yes in user_input_lower for yes in yes_list) and len(user_input_lower) <= 2:
        return True
    return False

def is_no(user_input):
    # Define the list of words indicating 'no'
    no_list = ["না", "নানা", "নও", "নোক", "ন", "নো"]
    
    # Process user input: strip whitespace, convert to lowercase, and split into words
    user_input_lower = user_input.strip().lower().split()
    
    # Check if any word in no_list is in the user input
    if any(no in user_input_lower for no in no_list) and len(user_input_lower) <= 2:
        return True
    
    return False

def is_repeat_again(history, tag):
    # user_messages = [msg["content"].lower() for msg in history if msg["role"] == "user"]
    assistant_messages = [msg["content"].lower() for msg in history if msg["role"] == "assistant"]
    
    # repeat_not_needed_list = [
    #     "আমি আপনাকে কিভাবে সাহায্য করতে পারি?",
    #     "বিদায়! আপনার দিনটা সুন্দর কাটুক।"
    # ]
    
    if len(assistant_messages)>1:
        # last_user_message = user_messages[-1]
        # last_assistant_message = assistant_messages[-1]
        if tag=='repeat_again':
            return True
    return False

def is_conversation_finished(history, tag):
    
    user_messages = [msg["content"].lower() for msg in history if msg["role"] == "user"]
    assistant_messages = [msg["content"].lower() for msg in history if msg["role"] == "assistant"]
    
    if len(assistant_messages)>1:
        last_user_message = user_messages[-1]
        last_assistant_message = assistant_messages[-2]
        
        if tag=='goodbye':
            return True
        elif "আপনার কি আর কোন প্রশ্ন আছে?" in last_assistant_message:
            if is_no(last_user_message):
                return True
    return False

def is_agent_calling(history, tag):
    user_messages = [msg["content"].lower() for msg in history if msg["role"] == "user"]
    assistant_messages = [msg["content"].lower() for msg in history if msg["role"] == "assistant"]
    
    if len(assistant_messages)>1:
        last_user_message = user_messages[-1]
        last_assistant_message = assistant_messages[-2]
        
        if tag=='agent_calling':
            return True
        elif "আপনি কি একজন এজেন্ট এর সাথে কথা বলতে চান?" in last_assistant_message:
            if is_yes(last_user_message):
                return True
    return False