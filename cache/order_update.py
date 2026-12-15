from pathlib import Path
p=Path('study/report.py')
s=p.read_text().replace("    print('Siglip'",r"""    order=pd.read_csv(P/'order.csv.gz')
    assert len(order)==8*2*3*32*7
    ot=order.groupby('bias').mean(numeric_only=True)
    assert (ot.variance>=ot.effect-1e-9).all()
    entries=[]
    for bias in [0.,.5,-.5,.9,-.9,1.,-1.]:
        a=ot.loc[bias]
        entries.append([('High' if bias>0 else 'Low' if bias<0 else 'Random'),abs(bias),a.old,a.neg,a.effect,a.below,a.variance])
    save_tex('arrival',entries)
    print('Siglip'""")
p.write_text(s)
p=Path('paper/main.tex')
s=p.read_text()
start=s.index(r'\begin{abstract}')+len(r'\begin{abstract}')
end=s.index(r'\end{abstract}')
abstract=r"""
When a photo classifier receives more labels, previously correct tags can become wrong. How much does it help to know which images trained the deployed classifier? We hold the enlarged support set fixed and vary which half arrived first. We derive a lower bound on negative flips for updates that ignore this history and construct a control that shuffles histories at identical accuracy. Across eight datasets, three vision--language encoders and two classifiers, doubling the shots corrects 7.39\% of predictions and breaks 3.34\%. Giving the previous classifier one quarter of the score reduces regressions to 2.31\%, versus 3.43\% after shuffling and a 2.96\% lower bound without history. This advantage shrinks when arrival order is predictable. Over three updates with identical endpoints, retaining history reduces cumulative regressions from 9.99 to 7.85 per hundred images.
"""
s=s[:start]+abstract+s[end:]
s=s.replace('A positive covariance alone need not suffice to beat the best possible placement of errors without history.',r'''A positive covariance alone need not suffice to beat the best possible placement of errors without history.

\subsection{How much can matching help?}
For each image the joint success probability is at most $\min(p_i,q_i)$. Writing $I=N_{\sw}-N_{\mat}$ gives a second limit,
\begin{equation}
 I\leq \E_i[\min(p_i,q_i)-p_iq_i]
 \leq \underbrace{\E_i[p_i(1-p_i)]}_{V_U}.
 \label{eq:ceiling}
\end{equation}
The last inequality holds because the middle expression for a fixed $p_i$ peaks at $q_i=p_i$. Thus disagreement about \emph{correctness} between plausible predecessors limits the value of matching. If they all get a query wrong, they might disagree on its class, yet no update can lose an old success there. Copying the predecessor attains the upper limit but forfeits all gains. The limit is useful for diagnosing the protocol even before fitting the updated models.

With only two histories there is also a direct link to the lower bound. Let $D$ be the fraction of test images on which exactly one predecessor is correct and $\delta=a-\E_i p_i$. The only possible values of $p_i$ are $0,1/2,1$, so the maximum in~\eqref{eq:dual} occurs at one of those three values. Substituting gives
\begin{equation}
 L_U(a)=\max\{0,-\delta,D/4-\delta/2\}.
 \label{eq:twohist}
\end{equation}
Even a more accurate shared classifier must lose some old successes whenever its gain is less than half the disagreement rate.''')
s=s.replace('A system constrained only in overall accuracy','A system constrained only by overall accuracy')
s=s.replace(r'\section{Limits and implications}',r'''\subsection{What if the annotation order is predictable?}
The same enlarged set can be compatible with very different annotation processes. Suppose a curator picks images that already resemble their class names. A later model may be able to reconstruct much of the old selection directly from $U$. Equation~\eqref{eq:ceiling} predicts that the value of the stored history is limited if the likely predecessors make similar decisions.

\begin{table}[t]
\caption{Simulated annotation policies on CLIP B/16. With probability $\rho$ per class the high- or low-margin half comes first. Old is predecessor accuracy. $I$ and $B$ are as in Table~\ref{tab:w}. $V$ bounds the pairing effect. All values except $\rho$ are on a 0--100 scale, and $\lambda=0.25$.}
\label{tab:arrival}
\tabstart
\begin{tabular}{lrrrrrr}
\toprule
First & $\rho$ & Old & $N_{\mat}$ & $I$ & $B$ & $V$\\
\midrule
\inputrows arrival.tex
\bottomrule
\end{tabular}
\end{table}

We simulate two selection policies on CLIP B/16. We rank the $2k$ examples within each class $c$ by their zero-shot margin $x^\top t_c-\max_{j\ne c} x^\top t_j$. Independently for each class and history, we select the top $k$ with probability $\rho$ and a uniform size-$k$ subset otherwise. The second policy selects the bottom $k$ instead of the top. All policies share 32 fresh enlarged sets per dataset and transition. We use 16 independent histories per set, since adding the complementary half would erase the intended selection bias. This also makes the random row in Table~\ref{tab:arrival} a separate control.

Selecting high-margin examples first improves the old model's accuracy relative to selecting low-margin examples first. Yet for both policies the advantage of pairing falls from 1.25~pp at $\rho=0$ to about 0.25~pp at $\rho=0.9$. Even at $\rho=0.5$, the matched update no longer beats the bound on average. At $\rho=1$, the old set is determined by the labeled union and the known selection rule. The pairing effect then vanishes exactly, while the negative flip rate remains above 2.6\%. Regression can therefore remain substantial even when storing the history provides no extra information.

\section{Discussion}''')
s=s.replace(r'''The bound concerns uncertainty about which support was deployed. If examples arrive in a predictable order, a classifier may infer their history from timestamps, source or content. A uniform panel would then describe a different problem. The calculation extends to nonuniform histories by replacing $p_i$ and the expectations with their weighted versions. Estimating realistic arrival probabilities requires longitudinal data.''',r'''The order experiment uses a synthetic selection rule. A zero-shot margin is a measure of agreement with the text encoder and may differ from human judgments of difficulty. In a real archive, timestamps, image sources or consecutive frames can reveal which images came first. To evaluate that setting, the histories and their probabilities should reflect the acquisition process. The bound extends to a nonuniform panel by taking weighted expectations in~\eqref{eq:p} and~\eqref{eq:cov}. Estimating realistic probabilities requires longitudinal data.

A deployed system need not store a separate encoder or all earlier predictions. For either primary classifier one can cache the old linear head and merge it with the refitted head once per update. Alternatively, if the labeled union is available, one membership bit per image identifies the earlier set and permits refitting the old head. Both choices assume a fixed feature space. Interpolating weights across incompatible encoder versions would require additional alignment.''')
s=s.replace("For evaluations intended to represent",r"""\section{Conclusion}
For evaluations intended to represent""")
s=s.replace(r'the primary mean $N$ by 0.0022~pp',r'the primary mean $N$ by less than 0.003~pp')
s=s.replace('The difference between those answers is visible even with simple linear image classifiers.', 'For random additions the answer is often no. When the acquisition rule makes the predecessor predictable, preserving its identity can add little.')
p.write_text(s)
print('abstract words',len(abstract.split()))
p=Path('study/figures.py')
p.write_text(p.read_text().replace('edgecolors=clr,c=clr,label=label','c=clr,label=label'))
p=Path('paper/refs.bib')
s=p.read_text().replace('and Alberto Del Bimbo','and {Del Bimbo}, Alberto').replace('and Wei Zhang and Rongyao','and Wei Zhang and Rongyao')
p.write_text(s)
