import sqlite3
import json
import os

def setup_database():
    # Paths
    db_path = os.path.join(os.path.dirname(__file__), 'recipes.db')
    json_path = os.path.join(os.path.dirname(__file__), 'data', 'recipes.json')

    # Connect to Database
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 1. Create Tables
    # Users table for your new Sign Up / Log In interface
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT, 
            email TEXT UNIQUE NOT NULL, 
            password TEXT NOT NULL
        )
    ''')
    
    # Drop and recreate recipes/ingredients tables to ensure schema is up-to-date
    cursor.execute('DROP TABLE IF EXISTS ingredients')
    cursor.execute('DROP TABLE IF EXISTS recipes')
    cursor.execute('''
        CREATE TABLE recipes (
            id INTEGER PRIMARY KEY AUTOINCREMENT, 
            name TEXT NOT NULL, 
            steps TEXT NOT NULL,
            nutrition_score INTEGER DEFAULT 50,
            calories INTEGER DEFAULT 0,
            protein INTEGER DEFAULT 0,
            carbs INTEGER DEFAULT 0,
            fat INTEGER DEFAULT 0
        )
    ''')
    cursor.execute('''
        CREATE TABLE ingredients (
            id INTEGER PRIMARY KEY AUTOINCREMENT, 
            recipe_id INTEGER, 
            item TEXT NOT NULL, 
            quantity TEXT, 
            FOREIGN KEY (recipe_id) REFERENCES recipes (id)
        )
    ''')

    # 3. Load and Insert JSON Data
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            # Handle if JSON is a list or wrapped in a 'recipes' key
            if isinstance(data, list):
                recipes = data
            else:
                recipes = data.get('recipes', [])

            for r in recipes:
                # Insert Recipe (Steps stored as a JSON string)
                nutrition_score = r.get('nutrition_score', 50)
                nutrition = r.get('nutrition', {})
                calories = nutrition.get('calories', 0)
                protein = nutrition.get('protein', 0)
                carbs = nutrition.get('carbs', 0)
                fat = nutrition.get('fat', 0)
                cursor.execute(
                    'INSERT INTO recipes (name, steps, nutrition_score, calories, protein, carbs, fat) VALUES (?, ?, ?, ?, ?, ?, ?)',
                    (r['name'], json.dumps(r['steps']), nutrition_score, calories, protein, carbs, fat)
                )
                recipe_id = cursor.lastrowid

                # Insert Ingredients
                ingredients = r['ingredients']
                if isinstance(ingredients, dict):
                    # Dict format: {"potato": "300g", "tomato": "200g"}
                    for item_name, qty in ingredients.items():
                        cursor.execute(
                            'INSERT INTO ingredients (recipe_id, item, quantity) VALUES (?, ?, ?)',
                            (recipe_id, item_name.lower(), str(qty))
                        )
                elif isinstance(ingredients, list):
                    # List format: [{"item": "potato", "quantity": "300g"}, ...] or ["potato", ...]
                    for ing in ingredients:
                        if isinstance(ing, dict):
                            item = ing.get('item', '').lower()
                            qty = ing.get('quantity', 'as needed')
                        else:
                            item = str(ing).lower()
                            qty = 'as needed'
                        cursor.execute(
                            'INSERT INTO ingredients (recipe_id, item, quantity) VALUES (?, ?, ?)',
                            (recipe_id, item, qty)
                        )
        
        print(f"Successfully imported {len(recipes)} recipes!")
    else:
        print(f"Warning: JSON file not found at {json_path}. Skipping data import.")

    conn.commit()
    conn.close()
    print("Database Rebuilt and Users Table Checked!")

if __name__ == "__main__":
    setup_database()