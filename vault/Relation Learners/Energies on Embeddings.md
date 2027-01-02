#derivation #definition

> An energy on an embedding $z=\varphi(x)$, as in a joint-embedding architecture, is not yet a probability density on the data. This note says when it becomes one: with the determinant of the encoder if
> the dimensions agree, and with a reference law on the data in general. Without either, an encoder shifts the shares of the branches or gives a density that cannot be normalised.

> Sources: original to this repository; the change of variables and the disintegration of measures are standard. Asked for in F36, F37 ([[Backlog F Families]]) and L34 ([[Backlog L Learning]]).
>
> In Lean: `lean/Lenticulum/LatentDensity.lean` (2026-12-25, not reviewed by another model family)

Let $\varphi:X\to Z$ be the encoder and $E:Z\to\mathbb R$ the energy. *Proper* means that $e^{-E(\varphi(x))}$, with the stated factor, has a finite positive integral over the data.

## 1. The same dimension: track the volume

Let $X,Z=\mathbb R^n$, and let $\varphi$ be differentiable and injective on a measurable set $S$ of data. For "injective almost everywhere", let $S$ leave out a set of measure zero. Then

$$
\int_S |\det\partial\varphi(x)|\,e^{-E(\varphi(x))}\,dx=\int_{\varphi(S)}e^{-E(z)}\,dz ,
$$

and $\varphi$ takes the law with the density on the left to the latent law restricted to $\varphi(S)$ (`tracked_mass`, `tracked_law`). So:

- The energy on the data is $E(\varphi(x))-\log|\det\partial\varphi(x)|$. A proper latent energy is enough for it to have a finite integral (`tracked_mass_lt_top`). It has to be proper only on $\varphi(S)$.
- The normalising constant is that of $\varphi(S)$. It is the latent one only if the encoder reaches almost all of $Z$, and otherwise it depends on the encoder.
- **Several sheets.** If $\varphi$ is injective only on each of finitely many disjoint parts, a latent point counts once for each part that reaches it (`sheets_mass`). For $\varphi(x)=x^2$ on $(-1,2)$ the points
  $z<1$ count twice. The result is still proper, but the latent law it stands for is weighted by the number of sheets.

**Leaving the determinant out.** The energy $E(\varphi(x))$ alone stands for the latent density $e^{-E(z)}/|\det\partial\varphi|$, taken at the data point behind $z$ (`untracked_law`). This needs
$\det\partial\varphi\neq0$ on the data. An injective differentiable map can have the determinant zero on a set of positive measure. The encoder takes such a set to a set of measure zero, and the untracked law has no latent density there. For a proper energy this is the right law
exactly if $|\det\partial\varphi|$ is constant almost everywhere on $S$ and the constant is not zero (`untracked_iff` for the constant), for example for an invertible linear encoder.

*Example.* The latent law has two equal, well separated branches at $z=\pm3$. The encoder is $\varphi(x)=x$ for $x\le0$ and $\varphi(x)=4x$ for $x>0$. With the determinant the branches have the shares $\tfrac12,\tfrac12$ on the data. Without
it they have $\tfrac45,\tfrac15$: the stretched branch loses. This is the error of calibration that F37 wants to measure.

**A query tracks only the free channel.** For an energy $E(\chi(x),\psi(y))$ of two embeddings and a given $x$, the density of $y$ needs $|\det\partial\psi(y)|$ and not the determinant of $\chi$, which does not depend on $y$ and cancels
(`conditional_mass`). So the correction depends on the polarity, and one untracked energy cannot serve both directions unless both determinants are constant and not zero.

## 2. An encoder that drops something

A useful encoder usually has a smaller dimension and forgets. Then there is no determinant. In general

$$
\int_X e^{-E(\varphi(x))}\,\mu(dx)=\int_Z e^{-E(z)}\,(\varphi_*\mu)(dz),
$$

so what counts is the volume $\varphi_*\mu$ of the fibres (`mass_eq_map`). With the Lebesgue measure this fails in two ways:

- **Forgotten coordinates.** If $x=(z,n)$ and the encoder drops $n\in\mathbb R^d$, $d\ge1$, the integral is infinite for every energy (`mass_top_of_nuisance`).
- **A bounded energy.** If $E(\varphi(x))\le B$ on data of infinite volume, the integral is infinite, whatever the encoder is (`mass_top_of_bounded`). This covers a collapsed, constant encoder. It also covers every
  continuous energy on embeddings that are normalised to a sphere of finite dimension, the usual choice with a cosine similarity.

On a bounded set of data with a bounded energy both are harmless: the integral is finite. The law along the fibres is then the one that the volume and the encoder give, by default and not by learning.
It is uniform if the encoder drops coordinates of a product, but not in general: for $\varphi(x,y)=y/x$ on $[1,2]\times[0,1]$ the density along a fibre grows like $x$.

## 3. A reference law repairs it

Let $\pi$ be a probability law on the data, and take the density $e^{-E(\varphi(x))}$ with respect to $\pi$. It is proper for every measurable encoder and every measurable energy with a lower bound, and the integral is at
most $e^{-b}$ for the bound $b$ (`reference_mass`). No determinant is needed.

The reference then decides everything the encoder forgets. If $\pi$ has the latent law $m$ and the laws $\kappa_z$ along the fibres, the result has the latent law $e^{-E}m$, up to the constant, and the same $\kappa_z$
(`reference_fibres`). So the energy can only correct the latent law, and a sample needs the reference for the rest.

## 4. What this means for F36, F37 and L34

- A joint embedding with an energy and nothing else is a score for comparing candidates. It becomes a law through the determinant (§1) or a reference (§3). A factor should say which one it uses.
- Noise-contrastive training against a fixed, known reference learns a density relative to that reference, so it has the form of §3. The reference should be stored with the factor.
- Collapse is visible here: a constant encoder leaves the reference unchanged, and without a reference and on unbounded data it is improper.

Not in Lean: the example with the two branches, which is computed by hand and by a numerical integral, and the remarks of §4. Not treated: nonlinear encoders to a smaller dimension through the coarea formula (the linear case is `linear_coarea`, [[Geometry and Mass of a Relation]] §2), and what a
stop-gradient or a moving-average target does to the energy.
