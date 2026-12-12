# 8. References

Part 8 of [The Theory of the Depth Knob](README.md). Previous: [7. The check on the plain arm](07_The_Check_on_the_Plain_Arm.md).

**What this part is (2026-12-12).** The works cited in parts 1 to 7, with where each is used.

## External

- **Benamou, J.-D., and Brenier, Y. (2000).** A computational fluid mechanics solution to the Monge–Kantorovich mass transfer problem. *Numerische Mathematik* 84(3), 375–393. The dynamic formulation of optimal transport: the straight path at constant speed has the least kinetic energy (part 5, §5.1).
- **Boyd, S., and Vandenberghe, L. (2004).** *Convex Optimization.* Cambridge University Press. §4.7, vector optimisation and scalarisation (part 6, §6.1).
- **Bröcker, J. (2009).** Reliability, sufficiency, and the decomposition of proper scores. *Quarterly Journal of the Royal Meteorological Society* 135(643), 1512–1519. The split of a proper score into a refinement term and a miscalibration term (part 3, §3.4).
- **Cai, H., Gan, C., Wang, T., Zhang, Z., and Han, S. (2020).** Once-for-all: Train one network and specialize it for efficient deployment. *ICLR 2020.* One run for many deployment settings (parts 2, §2.4, and 6, §6.4).
- **DeGroot, M. H., and Fienberg, S. E. (1983).** The comparison and evaluation of forecasters. *Journal of the Royal Statistical Society, Series D (The Statistician)* 32(1/2), 12–22. A calibrated forecaster that is sufficient for another scores at least as well under every proper scoring rule (part 3, Corollary 2a).
- **Dupont, E., Doucet, A., and Teh, Y. W. (2019).** Augmented neural ODEs. *NeurIPS 2019.* The flow of an ODE is a homeomorphism, which limits what it can represent (part 6, §6.5).
- **Finlay, C., Jacobsen, J.-H., Nurbekyan, L., and Oberman, A. M. (2020).** How to train your neural ODE: the world of Jacobian and kinetic regularization. *ICML 2020.* The kinetic-energy penalty of arm KB-KE (parts 1, §1.6, and 5, §5.4).
- **Frans, K., Hafner, D., Levine, S., and Abbeel, P. (2024).** One step diffusion via shortcut models. arXiv:2410.12557. One network conditioned on its step size, trained so that one large step matches two smaller ones (part 2, §2.4).
- **Geshkovski, B., Letrouit, C., Polyanskiy, Y., and Rigollet, P. (2023).** A mathematical perspective on Transformers. arXiv:2312.10794. Tokens as interacting particles in depth time (part 1, §1.2).
- **Gneiting, T., and Raftery, A. E. (2007).** Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association* 102(477), 359–378 (part 3, §3.4).
- **Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017).** On calibration of modern neural networks. *ICML 2017.* The expected calibration error with equal-width confidence bins (parts 1, §1.5, and 7).
- **Hairer, E., Lubich, C., and Wanner, G. (2006).** *Geometric Numerical Integration*, 2nd ed. Springer. §II.5, splitting methods and their order (part 1, §1.7).
- **Hairer, E., Nørsett, S. P., and Wanner, G. (1993).** *Solving Ordinary Differential Equations I: Nonstiff Problems*, 2nd ed. Springer. §II.3, the global error of one-step methods by telescoping local errors (part 5, Proposition 8).
- **Hinton, G., Vinyals, O., and Dean, J. (2015).** Distilling the knowledge in a neural network. arXiv:1503.02531 (part 2, §2.4).
- **Kelly, J., Bettencourt, J., Johnson, M. J., and Duvenaud, D. (2020).** Learning differential equations that are easy to solve. *NeurIPS 2020.* Penalising higher time derivatives of the solution; the second derivative is the continuous form of $S_{2}$ (part 5, §5.2).
- **Leimkuhler, B., and Matthews, C. (2013).** Rational construction of stochastic numerical methods for molecular sampling. *Applied Mathematics Research eXpress* 2013(1), 34–56. The BAOAB splitting (part 1, §1.2).
- **Liu, X., Gong, C., and Liu, Q. (2022).** Flow straight and fast: Learning to generate and transfer data with rectified flow. arXiv:2209.03003 (ICLR 2023). Straight paths make few-step integration accurate (part 5, §5.1).
- **Menon, A. K., Rawat, A. S., Reddi, S. J., Kim, S., and Kumar, S. (2021).** A statistical perspective on distillation. *ICML 2021.* A teacher's distribution in place of the label lowers the variance of the empirical risk, at the cost of a bias (part 6, §6.3).
- **Miettinen, K. (1999).** *Nonlinear Multiobjective Optimization.* Kluwer. Pareto optimality and scalarisation (part 6, §6.1).
- **Norcliffe, A., Bodnar, C., Day, B., Simidjievski, N., and Liò, P. (2020).** On second order behaviour in augmented neural ODEs. *NeurIPS 2020* (part 6, §6.5).
- **Salimans, T., and Ho, J. (2022).** Progressive distillation for fast sampling of diffusion models. *ICLR 2022* (part 2, §2.4).
- **Sander, M. E., Ablin, P., and Peyré, G. (2022).** Do residual neural networks discretize neural ordinary differential equations? *NeurIPS 2022* (part 6, §6.5).
- **Song, Y., Dhariwal, P., Chen, M., and Sutskever, I. (2023).** Consistency models. *ICML 2023* (part 2, §2.4).
- **Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., and Wojna, Z. (2016).** Rethinking the Inception architecture for computer vision. *CVPR 2016.* Label smoothing (part 2, §2.4).
- **Yu, J., and Huang, T. (2019).** Universally slimmable networks and improved training techniques. *ICCV 2019.* In-place distillation (part 2, §2.4).
- **Zhang, L., Song, J., Gao, A., Chen, J., Bao, C., and Ma, K. (2019).** Be your own teacher: Improve the performance of convolutional neural networks via self distillation. *ICCV 2019* (part 2, §2.4).

## Companion notes

- [The_Depth_Knob_Screen.md](../The_Depth_Knob_Screen.md): the scheme, the arms KB and KB-KE, the baseline readings and the calls.
- [Two_Kinds_of_Refinement.md](../Two_Kinds_of_Refinement.md): the per-layer flow against the whole-stack walk, and why models trained at one count refine badly over the whole stack.
- [The_Variable_Step_Branch_Probe.md](../The_Variable_Step_Branch_Probe.md): variable-step training at 8, 12 and 16 steps on SR2-NP-L8-2B.
- [The_Flow_Gap_Bound.md](../The_Flow_Gap_Bound.md): the trained integrator and the per-layer flow gap.
- [The_Plain_Arm_From_Scratch.md](../../layernorm/The_Plain_Arm_From_Scratch.md): SR2-NP-L8-LN0, the model the theory is checked on.
