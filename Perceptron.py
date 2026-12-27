import numpy as np
import matplotlib.pyplot as plt

class Perceptron:
    def __init__(self, wspolczynnik_nauki=0.1, liczba_epok=1000):
        self.eta = wspolczynnik_nauki
        self.liczba_epok = liczba_epok
        self.wagi = None
        self.historia_bledow = []

    def funkcja_aktywacji(self, suma_wazona):
        return 1 if suma_wazona >= 0 else -1

    def oblicz_wyjscie(self, x):
        suma_wazona = np.dot(x, self.wagi)
        return self.funkcja_aktywacji(suma_wazona)

    def trenuj(self, dane_wejsciowe, oczekiwane_wyjscie):
        liczba_cech = dane_wejsciowe.shape[1]
        self.wagi = np.zeros(liczba_cech)
        
        for epoka in range(self.liczba_epok):
            bledy_w_epoce = 0
            indeksy = np.arange(dane_wejsciowe.shape[0])
            np.random.shuffle(indeksy)
            
            for i in indeksy:
                xi = dane_wejsciowe[i]
                cel = oczekiwane_wyjscie[i]
                przewidywanie = self.oblicz_wyjscie(xi)
                
                if przewidywanie != cel:
                    zmiana = self.eta * (cel - przewidywanie)
                    self.wagi += zmiana * xi
                    bledy_w_epoce += 1
            
            self.historia_bledow.append(bledy_w_epoce)
            
            if bledy_w_epoce == 0:
                print(f"Nauka zakończona sukcesem w epoce {epoka + 1}!")
                break
        return self

dane_uczace = np.array([
    [1, -3, -4],
    [1, -2,  1],
    [1,  0,  1],
    [1,  2,  2],
    [1, -2, -4],
    [1,  0, -2],
    [1,  2,  1],
    [1,  3, -4]
])

wyniki = np.array([-1, -1, -1, -1, 1, 1, 1, 1])

neuron = Perceptron(wspolczynnik_nauki=0.1, liczba_epok=100)
neuron.trenuj(dane_uczace, wyniki)

print("Wyliczone wagi (bias, w1, w2):", neuron.wagi)

plt.figure(figsize=(8, 6))

plt.scatter(dane_uczace[wyniki==-1, 1], dane_uczace[wyniki==-1, 2], 
            color='red', marker='o', label='Klasa -1')
plt.scatter(dane_uczace[wyniki==1, 1], dane_uczace[wyniki==1, 2], 
            color='blue', marker='x', label='Klasa 1')

zakres_x = np.linspace(-4, 4, 100)
if neuron.wagi[2] != 0:
    wykres_y = -(neuron.wagi[0] + neuron.wagi[1] * zakres_x) / neuron.wagi[2]
    plt.plot(zakres_x, wykres_y, color='green', label='Prosta rozdzielająca')

plt.title('Wizualizacja działania Perceptronu')
plt.xlabel('Oś X1')
plt.ylabel('Oś X2')
plt.legend()
plt.grid(True)
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)
plt.show()
