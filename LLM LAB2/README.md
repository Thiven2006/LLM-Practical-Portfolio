# PlateShare: Save Food, Save Money

**Module:** PUSL 3205 - Large Language Models and Generative AI
**Lab 2:** AI in Everyday Challenges
**Topic:** The Food Waster
**Team:** [Group number, names and student IDs]

## 1. Problem
University students often buy more food than they can eat, forget food they have stored, or throw away leftovers because they do not know what to do with them. At the same time, other students are looking for affordable food.

## 2. Product Concept
PlateShare is a proposed mobile app that helps students track their food, use it before it spoils, and offer surplus food to other students for free or at a low price.

## 3. Target Users
- Students living in hostels or boarding places
- Students on a tight budget
- Campus canteens and nearby food shops with unsold food

## 4. Key Features
| Feature | What it does | Role of the LLM |
|---|---|---|
| Smart Pantry | Records food by typing or voice | Turns "half a loaf of bread and 3 eggs" into structured items |
| Expiry Reminders | Alerts the user before food spoils | Writes short, friendly reminders |
| Leftover Chef | Suggests recipes from available food | Generates simple, low-cost recipes |
| Share Corner | Lists surplus food for other students | Drafts the listing and flags missing details |
| Buy Less Planner | Builds a shopping list | Suggests quantities from past waste |
| Impact Tracker | Shows food and money saved | Summarises weekly progress |

Expiry dates are calculated by app rules and user input. The LLM does not decide whether food is safe to eat.

## 5. User Flow
1. The student adds food to the Smart Pantry.
2. The app sends a reminder before the expiry date.
3. The student chooses to cook it or share it.
4. Another student reserves a shared item and collects it on campus.
5. The Impact Tracker is updated.

## 6. Visual Mock-up
```
+--------------------------+   +--------------------------+
|  PlateShare       Home   |   |  Leftover Chef           |
|--------------------------|   |--------------------------|
|  Use soon                |   |  You have:               |
|  ! Milk        1 day     |   |  rice, eggs, carrot      |
|  ! Bread       2 days    |   |                          |
|    Eggs        6 days    |   |  Try: Egg Fried Rice     |
|                          |   |  Time: 15 min            |
|  [ + Add food ]          |   |  [ View steps ]          |
|--------------------------|   |--------------------------|
| Home  Chef  Share  Stats |   | Home  Chef  Share  Stats |
+--------------------------+   +--------------------------+

+--------------------------+   +--------------------------+
|  Share Corner            |   |  My Impact               |
|--------------------------|   |--------------------------|
|  Rice & curry (1 pack)   |   |  This week (sample data) |
|  Rs. 150 | Hostel A      |   |  Items saved:      7     |
|  Pick up before 8 pm     |   |  Money saved:  Rs. 900   |
|  [ Reserve ]             |   |  Items wasted:     1     |
|                          |   |                          |
|  [ + Share my food ]     |   |  [ Plan next shop ]      |
|--------------------------|   |--------------------------|
| Home  Chef  Share  Stats |   | Home  Chef  Share  Stats |
+--------------------------+   +--------------------------+
```

## 7. Development Process Using an LLM
| Stage | Example prompt |
|---|---|
| Understand the problem | "List the main reasons university students waste food." |
| Generate ideas | "Suggest five product ideas that reduce student food waste." |
| Select features | "Rank these features by usefulness and ease of building." |
| Name the product | "Suggest short names for a food saving and sharing app." |
| Design the screens | "Create a simple mobile wireframe for these features." |
| Find weaknesses | "Act as a critical student user. What would stop you using this app?" |

## 8. Proposed Technology
- **Frontend:** Flutter or React Native
- **Backend:** Python (FastAPI)
- **Database:** SQLite for a prototype
- **LLM:** Llama 3.2 3B through Ollama

## 9. Limitations and Safety
- LLM recipes and suggestions can be wrong, so users should check them.
- Shared food needs preparation time, storage details and allergen information.
- Users should be verified university members, with a way to report unsafe listings.
- The app depends on users keeping the pantry up to date.

## 10. Future Improvements
- Photo and receipt scanning
- Sinhala and Tamil support
- Partnerships with campus canteens

## 11. Presentation Plan (2-3 minutes)
1. Problem (30 seconds)
2. Product and features (60 seconds)
3. Mock-up (30 seconds)
4. Development process and LLM use (45 seconds)
