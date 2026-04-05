def check_allergy(text, user_allergies):
    found = []

    for item in user_allergies:
        if item.lower() in text:
            found.append(item)

    if found:
        return True, f"⚠️ Allergy Alert: {', '.join(found)}"
    
    return False, "Safe"