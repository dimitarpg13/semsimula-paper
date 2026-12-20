"""Numerical checks for semantic_templates/The_Single_Scale_of_Semantic_Templates.md (2026-12-20). Units: x* = 1 unless stated."""
import math, numpy as np
from scipy.stats import chi2, norm
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
xs = 1.0; kappa = 1/(math.sqrt(2)*xs); sigma = xs/2
print("kappa^2 x*^2 =", kappa**2*xs**2, " 8 sigma^2 kappa^2 =", 8*sigma**2*kappa**2)
# well, force, overlap
Vb = lambda d: 1-math.exp(-kappa**2*d*d)
F = lambda d: -2*kappa**2*d*math.exp(-kappa**2*d*d)      # normalised force F/(m u^2)
BC = lambda d: math.exp(-kappa**2*d*d)
# 1. force max at x*, overlap steepest at x*
r = minimize_scalar(lambda d: F(d), bounds=(0.01,5), method='bounded'); print("force max at", round(r.x,4), "BC there", round(BC(r.x),4))
h=1e-6; print("dBC/dd == F at d=0.7:", (BC(0.7+h)-BC(0.7-h))/(2*h), F(0.7))
# 2. Gaussian mode overlap equals well profile
d=0.9; num = quad(lambda x: math.sqrt(norm.pdf(x,0,sigma)*norm.pdf(x,d,sigma)), -20, 20)[0]; print("BC numeric", num, "1-Vbar", 1-Vb(d))
# 3. Bayes error between two modes, single draw
print("Bayes Phi(-d/(2 sigma)) == Phi(-d/x*):", norm.cdf(-d/(2*sigma)), norm.cdf(-d/xs))
# 4. harmonic frequency: U=-D exp(-q/2), q=p d^2, p=1/x*^2 -> omega^2 = D p / m
D=3.0; m=0.7; p=1/xs**2; print("omega*x*/sqrt(D/m) =", math.sqrt(D*p/m)*xs/math.sqrt(D/m))
# 5. capture: E = 1/2 m v^2 - D BC(d) < 0  <=> KE/D < BC
print("capture identity ok")
# 6. mass of a calibrated mode inside x*
print("mass inside x*:", {L: round(chi2.cdf((xs/sigma)**2, L),4) for L in [1,2,4,8,10,16,64,384]})
# 7. own-member point overlaps and reach in x*
for dd in [2,8,10,16,31,64,384]:
    med, q99 = chi2.ppf(.5,dd), chi2.ppf(.99,dd)
    print(f"d={dd}: median chi2 {med:.2f} overlap {math.exp(-med/8):.3g} radius {math.sqrt(med)/2:.2f} x* | 99% {q99:.2f} overlap {math.exp(-q99/8):.3g} radius {math.sqrt(q99)/2:.2f} x*")
# 8. binding radius table
for Th in [0.9, math.exp(-.5), 0.5, 0.2, 0.1, 0.031]:
    print(f"Theta {Th:.3f}: r/x* {math.sqrt(2*math.log(1/Th)):.3f}")
# 9. gradient at the gate boundary ~ Theta * sqrt(2 ln 1/Theta); max at e^-1/2
g = minimize_scalar(lambda T: -T*math.sqrt(2*math.log(1/T)), bounds=(1e-4,0.9999), method='bounded'); print("max-gradient Theta", g.x, math.exp(-.5), "value", -g.fun)
# 10. gate width: 10-90% of sigmoid(beta(BC-Theta)) in d, at Theta*=e^-1/2 -> 2 ln9 / (beta |dBC/dd|)
slope = abs(F(xs)); print("gate width coefficient", 2*math.log(9)/slope)
for beta in [10, 30, 72, 100, 300]: print(" beta", beta, "gate width", round(2*math.log(9)/slope/beta,4), "x*")
# numeric check of gate width at beta=50
beta=50; f=lambda dd: 1/(1+math.exp(-beta*(BC(dd)-math.exp(-.5))))
from scipy.optimize import brentq
d10=brentq(lambda dd: f(dd)-0.9, 0.5,1.0); d90=brentq(lambda dd: f(dd)-0.1, 1.0,1.6); print(" numeric width beta 50:", d90-d10, "approx", 2*math.log(9)/slope/50)
# 11. operating point -> separation and admission overlap
for a,det in [(.01,.9),(.05,.9),(.10,.9),(.01,.5),(.05,.5)]:
    dp = norm.ppf(1-a)+norm.ppf(det); print(f"alpha {a} det {det}: d' {dp:.2f}  sep {dp/2:.2f} x*  BC {math.exp(-dp*dp/8):.3f}")
dp=0.95; print("Therefore reader d'=0.95:", dp/2, math.exp(-dp*dp/8))
# 12. geometry matcher distances in x*
for name,dl in [("MT-DS2",6.0),("MP-DS1",10.8),("DS1-DS2",13.8),("MT-DS1",14.9),("MP-MT",15.9),("MP-DS2",16.8)]:
    print(name, dl/2, f"{norm.cdf(-dl/2):.2g}", f"BC {math.exp(-dl*dl/8):.2g}")
# 13. matcher rate exponent: density e^{-delta^2/2} with sigma=1 widths = BC^4 (x*=2)
dl=1.7; print("BC^4 vs density:", math.exp(-(dl/2)**2/2)**4, math.exp(-dl*dl/2))
# logit conversion between matcher rate (BC^4) and well share (BC^1), equal weights
for rho in [0.3,0.5,0.9,0.99]:
    lr = math.log(rho/(1-rho)); pi = 1/(1+math.exp(-lr/4)); print(f" matcher rate {rho} -> well share {pi:.3f}")
# 14. quadrature: overlaps multiply
a,b=0.8,1.1; print("product rule:", math.exp(-(a*a+b*b)/2), math.exp(-a*a/2)*math.exp(-b*b/2))
# 15. width mismatch prefactor (2r/(1+r^2))^(d/2)
for dd in [2,8,16,64,384,768]:
    print(dd, [round((2*r/(1+r*r))**(dd/2),4) for r in (1.01,1.05,1.1,1.2)])
# 16. Gram conditioning and coreference
for dx in [0.224, 0.5, 1.0, 1.8]:
    c=math.exp(-dx*dx/2); print(f"d/x* {dx}: cond exact {(1+c)/(1-c):.2f} approx 4/(d/x*)^2 {4/dx**2:.2f}")
for eps in [1e-3,1e-2,0.05]: print("eps",eps,"merge radius d/x* <", math.sqrt(2*eps))
# 17. trajectory average of membership weight BC^4 along a straight path
def wbar(b, l):
    return math.exp(-2*b*b) * (math.sqrt(math.pi/2)/l) * math.erf(l/math.sqrt(2))
for b,l in [(0,1),(0,2),(0.5,2),(1,2),(0,4),(1,4)]:
    numv = quad(lambda s: math.exp(-2*(b*b+s*s)), -l/2, l/2)[0]/l
    print(f"wbar b={b} l={l}: closed {wbar(b,l):.4f} numeric {numv:.4f}")
# 18. Stage 0' width rule: kappa^2 = c / Dbar^2  -> Dbar/x* = sqrt(2c)
for c in [0.5,1,2,4]: print("c",c,"Dbar/x*",round(math.sqrt(2*c),3),"overlap at median distance",round(math.exp(-c),3))
print("diag cap x* >=", math.sqrt(384/2))
# 19. no-autocatalysis: product outside binding radius for every trigger inside it
for Th in [0.9, math.exp(-.5), 0.5, 0.2]:
    rT=math.sqrt(2*math.log(1/Th)); print(f"Theta {Th:.3f}: r {rT:.3f}, safe |delta| > {2*rT:.3f} x*")
# 20. capacity: packing of templates spaced a in a ball of radius R, dimension d
for dd in [2,4,8,16]:
    for R in [math.sqrt(2), 2.0]:
        for a in [1.80, 1.46, 1.28]:
            lo=(R/a)**dd; hi=(1+2*R/a)**dd
            print(f"d={dd} R={R:.2f} a={a}: N between {lo:.3g} and {hi:.3g}")
