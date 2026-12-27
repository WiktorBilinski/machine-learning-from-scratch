import random
import math
from fpdf import FPDF  

try:
    lines = open('iris.data', 'r').readlines()
except FileNotFoundError:

    exit()

def is_float(element):
    try:
        converted = float(element)
        return converted
    except ValueError:
        return None

float_set = [] 
labels = [] 

for line in lines:
    row = line.strip().split(",") 
    if len(row) < 2: continue # jesli 
    labels.append(row[-1])
    liczby = []

    for x in row:
        wsad = is_float(x)
        if wsad is not None: 
            liczby.append(wsad) 
    float_set.append(liczby)

float_cols = {} 
num_columns = len(float_set[0]) 
num_rows = len(float_set)       

for col_idx in range(num_columns): 
    current_col = []
    for row_idx in range(num_rows): 
        val = float_set[row_idx][col_idx]
        current_col.append(val)
    float_cols[col_idx] = current_col

x_norm_dict = {} 

for klucz in sorted(float_cols.keys()):
    lista = float_cols[klucz]   
    minimum = min(lista)        
    maksimum = max(lista)       
    roznica = maksimum - minimum 
    znormalizowana_lista = []   

    for x in lista:
        if roznica == 0:
            wsad = 0 
        else:
            wsad = (x - minimum) / roznica
        znormalizowana_lista.append(wsad)
    x_norm_dict[klucz] = znormalizowana_lista

full_dataset = []

for i in range(num_rows):
    new_row = []
    for k in sorted(x_norm_dict.keys()):
        new_row.append(x_norm_dict[k][i])
    new_row.append(labels[i])
    full_dataset.append(new_row)

print("Znormalizowane kolumny:")
print(x_norm_dict)

def split_data(dataset, split_ratio=0.6):
    data_copy = list(dataset)
    random.shuffle(data_copy) 
    
    split_index = int(len(data_copy) * split_ratio)
    
    train_set = data_copy[:split_index]
    test_set = data_copy[split_index:]
    return train_set, test_set

train_data, test_data = split_data(full_dataset)

print(f"Dane uczące: {len(train_data)} szt.")
print(f"Dane testowe: {len(test_data)} szt.")

def dist_euclidean(row1, row2):
    distance = 0.0
    for i in range(len(row1)-1):
        distance += (row1[i] - row2[i])**2
    return math.sqrt(distance)

def dist_manhattan(row1, row2):
    distance = 0.0
    for i in range(len(row1)-1):
        distance += abs(row1[i] - row2[i])
    return distance

def get_neighbors(train, test_row, k, metric_func):
    distances = []
    for train_row in train:
        dist = metric_func(test_row, train_row)
        distances.append((train_row, dist))
    
    distances.sort(key=lambda x: x[1])
    
    neighbors = []
    for i in range(k):
        neighbors.append(distances[i][0])
    return neighbors

def predict_classification(train, test_row, k, metric_func):
    neighbors = get_neighbors(train, test_row, k, metric_func)
    output_values = [row[-1] for row in neighbors] 
    
    prediction = max(set(output_values), key=output_values.count)
    return prediction



def run_experiment(train, test, k_values, metrics):
    print("\n --- WYNIKI EKSPERYMENTU ---")
    print(f"{'Metryka':<15} | {'k':<5} | {'Dokładność'}")
    print("-" * 35)
    

    wyniki_dla_pdf = [] 
    
    for metric_name, metric_func in metrics.items():
        for k in k_values:
            correct = 0
            for row in test:
                prediction = predict_classification(train, row, k, metric_func)
                actual = row[-1]
                if prediction == actual:
                    correct += 1
            
            accuracy = (correct / len(test)) * 100
            print(f"{metric_name:<15} | {k:<5} | {accuracy:.2f}%")
            

            wyniki_dla_pdf.append([metric_name, k, accuracy])
            
    return wyniki_dla_pdf



def stworz_pdf(wyniki, nazwa_pliku="raport.pdf"):
    pdf = FPDF()
    pdf.add_page()
    
    # Nagłówek
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Raport Klasyfikacji Iris KNN", ln=True, align='C')
    pdf.ln(10)
    
    # Tabela nagłówki
    pdf.set_font("Arial", "B", 12)
    pdf.set_fill_color(200, 220, 255)
    pdf.cell(60, 10, "Metryka", 1, 0, 'C', 1)
    pdf.cell(40, 10, "k", 1, 0, 'C', 1)
    pdf.cell(60, 10, "Dokladnosc (%)", 1, 1, 'C', 1)
    
    # Tabela dane
    pdf.set_font("Arial", "", 12)
    for wiersz in wyniki:
        metryka = wiersz[0]
        k_val = str(wiersz[1])
        acc = f"{wiersz[2]:.2f}"
        
        pdf.cell(60, 10, metryka, 1)
        pdf.cell(40, 10, k_val, 1, 0, 'C')
        pdf.cell(60, 10, acc, 1, 1, 'C')
        
    try:
        pdf.output(nazwa_pliku)
        print(f"\n[PDF] Utworzono plik: {nazwa_pliku}")
    except Exception as e:
        print(f"Blad zapisu PDF: {e}")



metryki = {
    "Euklidesowa": dist_euclidean,
    "Manhattan": dist_manhattan
}
wartosci_k = [1, 3, 5, 7] 

if len(test_data) > 0:

    zebrane_wyniki = run_experiment(train_data, test_data, wartosci_k, metryki)
    

    stworz_pdf(zebrane_wyniki)
