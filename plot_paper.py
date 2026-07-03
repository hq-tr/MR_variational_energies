import numpy as np
import matplotlib.pyplot as plt

#GSFILENAME = "V1_gs.txt"
GSFILENAME = "V1_gs_qianhui.txt"
with open(GSFILENAME) as f:
		data = [list(map(float,x.split())) for x in f.readlines()[1:]]
		Negs = np.array([x[0] for x in data])
		Egs  = np.array([x[1] for x in data])

m,b = np.polyfit(Negs,Egs,1)
print("Linear fitting the ground state energy vs N_e gives")
print(f"slope = {m}")
print(f"intercept = {b}")

gsenergy = lambda Ne: Egs[np.where(Negs==Ne)[0][0]] if Ne in Negs else m*Ne+b

fig = plt.figure(figsize=(4,3.2))

x = np.linspace(min(Negs)-2,max(Negs)+2)
y = m*x + b
plt.plot(Negs, Egs, "x",label="ground state energy")
plt.plot(x,y,"k--",label="linear plot")
plt.xlabel(r"$N_e$")
plt.ylabel("E")
plt.title(r"$V_1$ energy of the Moore-Read ground state")
plt.tight_layout()
plt.savefig("ground_state_energy.pdf")
plt.savefig("ground_state_energy.svg")

plt.clf()
def read_data(filename):
	with open(filename) as f:
		data = [list(map(float,x.split())) for x in f.readlines()[1:]]
		Ne   = np.array([x[0] for x in data])
		E    = np.array([x[1] - gsenergy(x[0]) for x in data])
	return Ne, E

def plot_data(filename,marker,label,nqh=2,fit=True):
	Ne1,E1 = read_data(filename) # Assume two files have the same Ne
	print(E1)
	line,=plt.plot(1/Ne1,E1,marker,markerfacecolor="none",label=label)
	plt.xlabel(r"1/$N_e$")
	plt.ylabel("Energy")
	m1,b1 = np.polyfit(1/Ne1,E1,1)
	print("-----")
	print(f"Linear fit result for {filename}")
	print(f"slope = {m1}, intercept = {b1}")
	xfit = np.linspace(0,1/min(Ne1),10)
	yfit = m1*xfit + b1
	if fit:
		plt.plot(xfit, yfit, "--",c=line._color,label="_nolegend_")
	return

plot_data("V1_1_qianhui.txt","o","1 anyon",1)
plot_data("V1_psi_qianhui.txt","x","ψ anyon",1)
plt.title("Self-energy w.r.t. LLL Coulomb")
plt.legend()
plt.tight_layout()
plt.xlim(left=0)
plt.savefig("Self_energy.svg")
plt.clf()

def plot_data_diff(filename1,filename2,marker,label,nqh=2):
	Ne1,E1 = read_data(filename1) # Assume two files have the same Ne
	Ne2,E2 = read_data(filename2)
	assert all(Ne1 == Ne2)
	line,=plt.plot(1/Ne1,(E1-E2)/2,marker,markerfacecolor="none",label=label)
	plt.xlabel(r"1/$N_e$")
	plt.ylabel("Energy")
	m1,b1 = np.polyfit(1/Ne1,(E1-E2)/2,1)
	print("-----")
	print(f"Linear fit result for difference in {filename1}, {filename2}")
	print(f"slope = {m1}, intercept = {b1}")
	xfit = np.linspace(0,1/min(Ne1),10)
	yfit = m1*xfit + b1
	plt.plot(xfit, yfit, "--",c=line._color,label="_nolegend_")
	return

plot_data_diff("V1_1-1_qianhui.txt","V1_psi-psi_qianhui.txt","o",r"$E_1-E_\psi$",2)
#plot_data_diff("1LLCoulomb_1-1_qianhui.txt","1LLCoulomb_psi-psi_qianhui.txt","v",r"1LL Coulomb",2)

# Find variational energy of 1
Ne1,E1 = read_data("V1_1_qianhui.txt")
m1,b1 = np.polyfit(1/Ne1,E1,1)
print("-----")
print(f"Linear fit result for 1-quasihole")
print(f"slope = {m1}, intercept = {b1}")

# Find variational energy of psi
Ne2,E2 = read_data("V1_psi_qianhui.txt")
m2,b2 = np.polyfit(1/Ne2,E2,1)
print("-----")
print(f"Linear fit result for ψ-quasihole")
print(f"slope = {m2}, intercept = {b2}")

print("Deviation from fit line = ")
print(E2 - ((1/Ne2)*m2 + b2))

# Intercept of linear fit is self-energy
# Plot (- ground state energy - Ne * self-energy)
E_gs_1  = np.array([gsenergy(n) for n in Ne1])
E_itr_1 = ((-1)*E_gs_1 - Ne1*E1)/Ne1

E_gs_2  = np.array([gsenergy(n) for n in Ne2])
# E_itr_2 = ((-1)*E_gs_2 - Ne2*E2)/(Ne2*(Ne2-1))
E_itr_2 = ((-1)*E_gs_2 - Ne2*E2)/Ne2

print("==========================")
m11,b11 = np.polyfit(1/Ne1,E_itr_1,1)
print("-----")
print(f"Linear fit result for 1-quasihole interaction")
print(f"slope = {m11}, intercept = {b11}")

m22,b22 = np.polyfit(1/Ne2,E_itr_2,1)
print("-----")
print(f"Linear fit result for ψ-quasihole interaction")
print(f"slope = {m22}, intercept = {b22}")

xfit  = np.linspace(0,np.max(1/Ne2),10)
yfit1 = m11*xfit + b11
yfit2 = m22*xfit + b22

line1, = plt.plot(xfit,yfit1,"--",label="_nolegend_")
line2, = plt.plot(xfit,yfit2,"--",label="_nolegend_")
plt.plot(1/Ne1,E_itr_1,"o",c=line1._color,markerfacecolor="none",label="1-interaction energy")
plt.plot(1/Ne2,E_itr_2,"v",c=line2._color,markerfacecolor="none",label="ψ-interaction energy")



plt.legend()
plt.title(r"$V_1^{2bdy}$ variational energy")
plt.xlim(left=0)
plt.tight_layout()
plt.savefig("MR_energy.pdf")
plt.savefig("MR_energy.svg")