import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# 1. ბაზისური მონაცემების გენერირება (3 სეგმენტი)
np.random.seed(42)
seg0 = np.random.multivariate_normal([30, 80], [[25, 0], [0, 25]], 30) # სტუდენტები
seg1 = np.random.multivariate_normal([90, 20], [[25, 0], [0, 25]], 30) # დამზოგველები
seg2 = np.random.multivariate_normal([60, 50], [[25, 0], [0, 25]], 30) # საშუალო კლასი

X = np.vstack((seg0, seg1, seg2))
y = np.array([0]*30 + [1]*30 + [2]*30)

segment_names = {
    0: "სტუდენტები / დაბალი შემოსავალი - მაღალი დანახარჯი",
    1: "დამზოგველები / მაღალი შემოსავალი - დაბალი დანახარჯი",
    2: "საშუალო კლასი / საშუალო შემოსავალი - საშუალო დანახარჯი"
}

# 2. მასშტაბირება
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. KNN მოდელის გაწვრთნა
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_scaled, y)

# 4. ახალი მომხმარებლის ხელით შეყვანა ტერმინალიდან
print("\n--- ახალი მომხმარებლის რეგისტრაცია ---")
try:
    user_income = float(input("შეიყვანეთ წლიური შემოსავალი (ათასებში, მაგ: 56): "))
    user_spending = float(input("შეიყვანეთ დანახარჯების ქულა (1-დან 100-მდე, მაგ: 57): "))
except ValueError:
    print("შეცდომა: გთხოვთ შეიყვანოთ მხოლოდ ციფრები!")
    exit()

new_customer = np.array([[user_income, user_spending]])
new_customer_scaled = scaler.transform(new_customer)

# პროგნოზი და ალბათობა
prediction = knn.predict(new_customer_scaled)[0]
probabilities = knn.predict_proba(new_customer_scaled)[0]

# 5. ვიზუალიზაცია (Decision Boundary)
x_min, x_max = X[:, 0].min() - 10, X[:, 0].max() + 10
y_min, y_max = X[:, 1].min() - 10, X[:, 1].max() + 10
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.5), np.arange(y_min, y_max, 0.5))

grid_points = np.c_[xx.ravel(), yy.ravel()]
grid_points_scaled = scaler.transform(grid_points)
Z = knn.predict(grid_points_scaled).reshape(xx.shape)

# ვზრდით ფანჯრის ვერტიკალურ ზომას (subplots_adjust-ისთვის), რომ ტექსტი ჩატიოს ქვემოთ
fig, ax = plt.subplots(figsize=(10, 8.5))
plt.subplots_adjust(bottom=0.25) # ვუტოვებთ ადგილს ქვედა ტექსტს

# ფონური ფერები და წერტილები
plt.pcolormesh(xx, yy, Z, cmap=plt.cm.Pastel1, alpha=0.8, shading='auto')
plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.Set1, edgecolor='k', s=50)

# შენი შეყვანილი მომხმარებელი (დიდი შავი ვარსკვლავი)
plt.scatter(new_customer[0, 0], new_customer[0, 1], c='black', marker='*', s=350, 
            label=f'ახალი მომხმარებელი (Pred: Segment {prediction})')

plt.title('მომხმარებელთა სეგმენტაცია KNN-ის გამოყენებით', fontsize=14, fontweight='bold')
plt.xlabel('წლიური შემოსავალი (k$)', fontsize=12)
plt.ylabel('ხარჯვის ქულა (1-100)', fontsize=12)
plt.legend(loc='upper right', fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)

# --- ტექსტის გამოტანა გრაფიკული ფანჯრის ქვემოთ ლამაზ ჩარჩოში ---
result_text = (
    f"=== ანალიზის შედეგები ===\n"
    f"-> შეყვანილი მონაცემები: შემოსავალი = {user_income}k$, დანახარჯი = {user_spending}\n"
    f"-> მიკუთვნებული სეგმენტი: კლასი {prediction} ({segment_names[prediction]})\n"
    f"-> სიახლოვის პროცენტული წილი მეზობლებთან:\n"
    f"   * სეგმენტი 0 (სტუდენტები): {probabilities[0]*100:.0f}%\n"
    f"   * სეგმენტი 1 (დამზოგველები): {probabilities[1]*100:.0f}%\n"
    f"   * სეგმენტი 2 (საშუალო კლასი): {probabilities[2]*100:.0f}%"
)

# figtext სვამს ტექსტს ფანჯრის კოორდინატებზე (0-დან 1-მდე მასშტაბში)
plt.figtext(0.15, 0.03, result_text, fontsize=11, fontfamily='monospace', fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.9, edgecolor='gray', boxstyle='round,pad=1'))

print("გრაფიკი წარმატებით აიგო. შედეგები ნაჩვენებია ფანჯრის ქვედა ნაწილში!")
plt.show()