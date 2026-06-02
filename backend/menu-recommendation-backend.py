import torch
from torch import nn

class PricePredictionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(31, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)

def calculate_all_expenses():
    return {item: potential_menu_items_complete_dictionary[item]['cost_usd'] for item in full_item_list}

def data_point_to_input(item_sold, day_of_year):
    input_tensor = torch.zeros((31))
    item_sold_index = potential_menu_item_to_index[item_sold]
    input_tensor[item_sold_index] = 1.0
    input_tensor[30] = day_of_year
    return input_tensor

def predict_selling_price(item_sold, day_of_year):
    input_tensor = data_point_to_input(item_sold, day_of_year)
    output_tensor = imported_model(input_tensor)
    return round(float(output_tensor), 2)

def predict_all_selling_prices(day_of_year):
    return {item: predict_selling_price(item, day_of_year) for item in full_item_list}

def calculate_all_expected_profits(day_of_year):
    selling_prices = predict_all_selling_prices(day_of_year)
    expenses = calculate_all_expenses()
    return {item: selling_prices[item] - expenses[item] for item in full_item_list}

def recommended_menu(day_of_year, menu_size = 10):
    expected_profits = calculate_all_expected_profits(day_of_year)
    sorted_items = sorted(
        expected_profits.items(),
        key=lambda x: x[1],
        reverse=True
    )
    selected_ordered_pairs = sorted_items[:menu_size]
    return [pair[0] for pair in selected_ordered_pairs], [(pair[0], round(pair[1], 2), potential_menu_item_to_index[pair[0]]) for pair in selected_ordered_pairs]

def required_ingredients(items):
    required_ingredients_list = set()
    for item in items:
        item_ingredients = potential_menu_items_complete_dictionary[item]['ingredients']
        required_ingredients_list.update(item_ingredients)
    return list(required_ingredients_list)

potential_menu_items_complete_dictionary = {}

with open("potential_menu_items.txt", "r") as f:
    for line in f:
        name, ingredients, cost = line.strip().split(",")

        potential_menu_items_complete_dictionary[name] = {
            "ingredients": ingredients[1:-1].split(";"),
            "cost_usd": float(cost)
        }

full_item_list = list(potential_menu_items_complete_dictionary.keys())

index_to_potential_menu_item = list(potential_menu_items_complete_dictionary.keys())
potential_menu_item_to_index = {index_to_potential_menu_item[i]: i for i in range(30)}

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

imported_model = PricePredictionModel()
imported_model.load_state_dict(torch.load("model.pth", map_location=device))
imported_model.to(device)
imported_model.eval()

# -------------
# TESTING
# -------------

print('(TESTING.)\n')
test_day_of_year = 216
item_list, detailed_item_list = recommended_menu(day_of_year = test_day_of_year, menu_size = 10)
print(f'Menu (Day {test_day_of_year}):\n{item_list}\n')
print(f'Detailed Menu (Day {test_day_of_year}):\n{detailed_item_list}\n')
print(f'Required Ingredients (Day {test_day_of_year}):\n{required_ingredients(item_list)}')