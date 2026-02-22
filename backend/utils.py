import sqlite3
import json
import re
import os

# Path to the database
DB_PATH = os.path.join(os.path.dirname(__file__), 'recipes.db')

def get_db_connection():
    """Establishes connection to SQLite database with Row factory."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def scale_value(value_str, servings):
    """
    Takes an ingredient quantity string (e.g., '200g') and scales it.
    If no number is found (e.g., 'as needed'), returns original text.
    """
    if not value_str or value_str == "None":
        return "as needed"
    
    # Use regex to find the numeric part (including decimals)
    match = re.search(r"(\d+\.?\d*)", str(value_str))
    
    # If no number is found, it's text like "as needed", so just return it
    if not match:
        return value_str

    # Extract the unit part (e.g., 'g', 'ml', 'cups')
    unit = re.sub(r"(\d+\.?\d*)", "", str(value_str)).strip()
    
    num = float(match.group(1))
    total = num * int(servings)
    
    # Formatting: Remove .0 if it's an integer, otherwise keep 1 decimal place
    val = str(int(total)) if total.is_integer() else f"{total:.1f}"
    return f"{val} {unit}".strip()

def scale_step_text(text, servings):
    """
    Finds numbers followed by units inside a sentence and scales them.
    Example: 'Add 100g paneer' -> 'Add 200g paneer' (if servings=2)
    """
    def replace_number(match):
        number = float(match.group(1))
        unit = match.group(2)
        scaled = number * int(servings)
        # Format result
        scaled_str = str(int(scaled)) if scaled.is_integer() else f"{scaled:.1f}"
        return f"{scaled_str}{unit}"

    # Regex finds numbers followed by common cooking units
    pattern = r"(\d+\.?\d*)\s*(g|kg|ml|tbsp|tsp|cup|pieces|piece)"
    return re.sub(pattern, replace_number, text, flags=re.IGNORECASE)

def calculate_nutrition_score(calories, protein, carbs, fat):
    """
    Calculate nutrition score (0-100) based on nutritional values.
    
    Scoring formula:
    - Base: 50 points
    - Protein: +1 point per 5g (max 20 points) - protein is healthy
    - Low calories: +20 points if <150cal, +10 if <250cal, 0 if >=250cal
    - Low fat: +15 points if <10g, +10 if <15g, +5 if <20g, 0 if >=20g
    - Fiber indicator (carbs): -5 points if very high carbs (>40g) - refined carbs
    
    This rewards: high protein, low calories, low fat, moderate carbs
    """
    score = 50  # Base score
    
    # Protein bonus (max +20)
    score += min(20, (protein // 5) * 1)
    
    # Calorie bonus (lower is better for this app's healthy focus)
    if calories < 150:
        score += 20
    elif calories < 250:
        score += 10
    # >= 250 cal = 0 bonus
    
    # Fat bonus (lower fat = higher score)
    if fat < 10:
        score += 15
    elif fat < 15:
        score += 10
    elif fat < 20:
        score += 5
    # fat >= 20 = 0 bonus
    
    # Carbs penalty (very high carbs not ideal)
    if carbs > 40:
        score -= 5
    
    # Clamp to 0-100 range
    return max(0, min(100, score))


def normalize_ingredient(name):
    """
    Normalize a spoken ingredient name so it matches DB entries.
    Strips plurals, extra whitespace, and common variations.
    """
    name = name.lower().strip()
    # Strip trailing 's' / 'es' to handle plurals (e.g. potatoes -> potato)
    if name.endswith('ies'):          # e.g. "cherries" -> "cherry"
        name = name[:-3] + 'y'
    elif name.endswith('oes'):        # e.g. "potatoes" -> "potato", "tomatoes" -> "tomato"
        name = name[:-2]
    elif name.endswith('es'):
        name = name[:-2]
    elif name.endswith('s') and not name.endswith('ss'):
        name = name[:-1]
    return name


def get_top_recipes(user_ingredients):
    """
    Recommend top 3 recipes based on:
      1) ingredient match count (>= 2 required)
      2) nutrition score (higher is better)
    Returns list of dicts with index, name, match_count, nutrition_score.
    """
    if not user_ingredients:
        return []

    conn = get_db_connection()

    like_clauses = []
    params = []
    for ing in user_ingredients:
        normalized = normalize_ingredient(ing)
        like_clauses.append('LOWER(i.item) LIKE ?')
        params.append(f'%{normalized}%')

    where = ' OR '.join(like_clauses)

    query = f'''
        SELECT r.id, r.name, r.nutrition_score, r.calories, r.protein, r.carbs, r.fat,
               COUNT(i.item) AS match_count
        FROM recipes r
        JOIN ingredients i ON r.id = i.recipe_id
        WHERE {where}
        GROUP BY r.id
        HAVING match_count >= 2
        ORDER BY match_count DESC, r.nutrition_score DESC
        LIMIT 3
    '''

    results = conn.execute(query, params).fetchall()
    conn.close()

    return [
        {
            "index": row['id'],
            "name": row['name'],
            "match_count": row['match_count'],
            "nutrition_score": row['nutrition_score'],
            "calories": row['calories'],
            "protein": row['protein'],
            "carbs": row['carbs'],
            "fat": row['fat']
        }
        for row in results
    ]

def get_recipe(recipe_id, servings):
    """
    Fetches full recipe data. Scales ingredients AND step numbers based on servings.
    """
    conn = get_db_connection()
    
    # Get recipe details
    recipe_row = conn.execute('SELECT * FROM recipes WHERE id = ?', (recipe_id,)).fetchone()
    # Get all ingredients for this recipe
    ing_rows = conn.execute('SELECT item, quantity FROM ingredients WHERE recipe_id = ?', (recipe_id,)).fetchall()
    
    conn.close()

    if not recipe_row:
        return {"error": "Recipe not found"}

    # 1. Scale quantities for the ingredient list
    scaled_ingredients = {row['item']: scale_value(row['quantity'], servings) for row in ing_rows}
    
    # 2. Scale numbers inside the instruction steps
    raw_steps = json.loads(recipe_row['steps'])
    scaled_steps = [scale_step_text(step, servings) for step in raw_steps]
    
    return {
        "name": recipe_row['name'],
        "ingredients": scaled_ingredients,
        "steps": scaled_steps
    }

def get_step(recipe_id, step_idx):
    """
    Fetches a specific step of the recipe for the cooking phase.
    """
    conn = get_db_connection()
    recipe_row = conn.execute('SELECT steps FROM recipes WHERE id = ?', (recipe_id,)).fetchone()
    conn.close()

    if not recipe_row:
        return {"done": True}

    steps = json.loads(recipe_row['steps'])

    if 0 <= step_idx < len(steps):
        return {
            "step": steps[step_idx], 
            "done": False
        }

    return {"done": True}