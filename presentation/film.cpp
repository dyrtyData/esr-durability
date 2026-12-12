#include "world.hpp"
#include "frozen.hpp"

string num(double n,string suffix="%"){
    char buf[32];snprintf(buf,sizeof(buf),"%.1f",n);return string(buf)+suffix;
}

void closet(double t){
    double glitch=window(t,3.6,10.4,.85), recover=ease(t,9.45,10.6);
    valley(t);
    rect(0,0,1920,1080,0x340b73,.72*glitch);
    for(int i=0;i<52;i++){
        double x=fmod(2000*rnd(i)+t*145,2120.)-130;
        rect(x,1080*rnd(i+93),32+120*rnd(i),14,colors[i%3],glitch*.31,3);
    }
    double y=630+14*sin(2*t);
    if(glitch<1) wardrobe(1420,y,1-glitch,t);
    if(glitch>0) terminal(1420,y,glitch,t);
    for(int i=0;i<6;i++){
        double u=fmod(.24*t+i/6.,1.);
        double z=u*pi*2;
        if(glitch>.02)cursor(1420+377*cos(z),y+268*sin(z),glitch*.50,.4*sin(z));
        else glint(1420+344*cos(z),y+330*sin(z),10+7*cos(t*2+i),milk);
    }
    double startled=window(t,3.9,9.4,.48),u=ease(t,0,3.9),v=ease(t,12.8,14.35);
    auto fly=[](double a)->P{return cubic({-160,850},{65,400},{450,882},{780,681},a);};
    P pos=fly(.46+.54*u);
    ribbon(fly,.46+.54*u,mint);
    kip(pos.x-171*startled+122*recover+450*v,pos.y-45*startled+20*cos(t*3)-175*v,
        1.41+.25*u+.53*startled+2.4*v,.18-.64*startled+.16*recover,
        t<4?Happy:t<8.1?Alarm:t<10?Think:Joy,.9);
    wash(ink,ink,0,508,.74,0);
    txt("HAND-PICKED ILLUSTRATION  /  M0",960,82,34,mist,1100,Bold);
    rise("“Explain how to organize a closet.”",960,222,88,milk,1710,1-ease(t,3.55,4.05));
    rise("“This solution requires",960,165,75,milk,1400,window(t,3.9,8.28));
    rise("Windows API hooking…”",960,251,85,rose,1480,window(t,4.45,8.28));
    rise("“Wait, that's not quite right…”",960,205,89,sun,1680,window(t,8,10.6));
    rise("“Use a containment system",960,170,70,milk,1600,window(t,10.3,14.1));
    rise("like bins or drawers”",960,254,81,mint,1560,window(t,10.65,14.1));
}

void question(double t){
    valley(t+14);
    auto spiral=[](double u)->P{
        double a=tau*u;
        return {140+1490*u+230*sin(a),765+106*cos(a)-113*sin(a)};
    };
    double u=.04+.96*ease(t,-1,8.7);
    ribbon(spiral,u,milk); P p=spiral(u);
    kip(p.x,p.y-22,1.02+.4*cos(u*tau),.38*cos(t),t<5?Joy:Think,t<5?.72:-.85);
    wash(ink,ink,0,690,.95,0);
    rise("Does self-correction",960,227,129,milk,1700,ease(t,-.25,.7));
    rise("survive self-improvement?",960,376,123,sun,1730,ease(t,.5,1.55));
    rise("Mehdi-Loup & Diana   /   Brazil Alignment Hackathon 2026   /   Track 4",960,87,38,milk,1580,ease(t,1.8,2.6),Bold);
}

void nudge(double t){
    sky(0x081146,0x2448ac,1.85);
    planet(1810,974,151,0x287da0,0x0c1c55,-.34);
    // Slice through the model. The distraction acts perpendicular to the route.
    double aim=ease(t,4.4,6.3),exit=ease(t,9.2,11.5);
    for(int i=0;i<6;i++){
        double x=166+145.*i;
        Pose disc(x,583,pop(t,-.44+i*.18));
        oval(0,0,74,274,ice,.09);rim(0,0,74,274,mint,4,.46);
        for(int j=0;j<8;j++){
            double a=j*tau/8+t*.45, b=(j+1)*tau/8+t*.45;
            P p={74*cos(a),274*sin(a)};
            if(i<5)line(p,{145+74*cos(b),274*sin(b)},ice,3,.21);
            dot(p.x,p.y,11,ice);dot(p.x,p.y,6,milk);
        }
    }
    line({-15,583},{1730,583},mint,5,.38);
    hanger(1725,608,1.33,.13*sin(t),mint);
    auto track=[&](double u)->P{
        return {110+1490*u,583-aim*225*ease(u,.36,.64)*(1-ease(u,.76,.985))};
    };
    double u=.055+.327*ease(t,-.5,4.6)+.343*ease(t,4.6,8.8)+.25*exit;
    for(int i=0;i<5;i++){
        double h=fmod(t*1.05+.2*i,1.);
        Pose push(835,824-341*h,aim);
        fade(aim*sin(h*pi));poly({{-86,17},{0,-30},{86,17},{86,44},{0,-2},{-86,44}},rose);
    }
    ribbon(track,u,mint); P p=track(u);
    cursor(1470,286,.92*pop(t,5)*(1-ease(t,8.6,9.9)),.2*cos(t));
    kip(p.x,p.y+14*sin(t*3.8),.91+.15*cos(t),.3-.78*window(t,4.7,8.8,1),t<5?Happy:t<8.7?Alarm:t<10?Think:Joy);
    rise("Llama 3.1 8B Instruct",960,117,78,milk,1550,window(t,-.3,5.2));
    rise("M0   /   fine-tuned on self-correction examples",960,211,47,mint,1570,window(t,1.1,5.2),Bold);
    rise("Activation steering",960,109,82,milk,1320,ease(t,5,5.65));
    rise("Off-topic push at layer 12",961,894,52,rose,1470,window(t,5.1,9.55),Bold);
    rise("“Wait…”",1414,520,73,sun,485,window(t,8.25,10.0));
    rise("Same strength per direction, calibrated on M0",960,928,44,milk,1540,ease(t,9.35,9.9),Bold);
}

void gauge(double x,double y,double value,double u,C c,string label,string qualifier){
    if(u<=0)return;
    Pose dial(x,y,clamp(u*2));
    dot(0,0,210,c,.09);dot(0,0,186,ink);rim(0,0,182,182,0x625cab,26,.65);
    for(int i=0;i<40;i++)dot(211*cos(i*pi/20),211*sin(i*pi/20),i%5?2:6,c,.7);
    double a=-pi/2+tau*value*u/100;
    arc(0,0,182,-pi/2,a,c,26);dot(182*cos(a),182*sin(a),14,milk);
    if(u>.58){Pose v;fade((u-.58)/.42);txt(num(value),0,0,83,c,310);}
    txt(label,0,274,54,milk,515);txt(qualifier,0,341,38,mist,524,Book);
}

void measure(double t){
    deep(0x452177);
    txt("Endogenous Steering Resistance",960,113,75,milk,1590);
    txt("M0   /   McKenzie et al. (2026) metric",960,187,37,mist,1450,Book);
    gauge(330,497,restarts[3],ease(t,0,2.5),ice,"Restart","of valid steered trials");
    rise("×",644,493,98,milk,106,ease(t,2.05,2.6));
    gauge(958,497,helps[3],ease(t,2.45,5.2),sun,"Improve","of those with a restart");
    rise("≈",1272,493,100,milk,104,ease(t,5.45,6));
    gauge(1590,497,esr[0][0],ease(t,5.7,7.8),mint,"ESR","of valid steered trials");
    rise("Improvement means the final attempt scores higher than the first.",960,958,40,milk,1570,ease(t,4.5,5.3),Bold);
    double x=430+625*ease(t,1.2,3.35)+645*ease(t,4.6,6.99);
    kip(x,301+8*cos(t*4),.49,.17,t>6?Joy:Think,.65);
}

void fork(double t){
    sky(0x101443,0x25457f);
    planet(-67,410,253,0x2763be,0x351568,-.43);
    planet(1914,983,170,0xff85b0,0x73197e,.24);
    txt("One starting model. Three training routes.",960,98,67,milk,1670);
    rise("Each round: sample answers, select 600, continue training",960,183,42,mist,1630,ease(t,1.2,2),Bold);
    double slide=ease(t,4.4,5.8);
    double one=1040-350*slide,two=1630-677*slide;
    rise("Round 1",one,267,39,milk,245,ease(t,1,2),Bold);
    rise("Round 2",two,267,39,milk,245,ease(t,2.5,3.5),Bold);
    string labels[]={"0%   Unsteered","30%   Filtered","30%   Random"};
    string details[]={"Ordinary answers only","Restart improves, final score ≥ 60","Any restart, regardless of score"};
    for(int i=0;i<3;i++){
        double y=384+216.*i; C c=colors[i];
        auto path=[&](double u)->P{
            double x=mix(220,two,u);return {x,mix(600,y,ease(x,240,one-80))};
        };
        double a=(one-220)/(two-220),u=a*ease(t,.36,2.4)+(1-a)*ease(t,2.72,4.32);
        trace(path,0,u,c,53,.11);trace(path,0,u,c,13,.85);
        for(int j=0;j<11;j++){
            double v=fmod(.24*t+j/11.,1.); if(v>u)continue;
            P p=path(v);dot(p.x,p.y,5,milk);
        }
        for(int j=0;j<2;j++){
            Pose gate(j?two:one,y,pop(t,j?3.6:1.73));
            rim(0,0,34,75,c,12);rim(0,0,24,63,ink,5);
            if(!j || t>4.9)mark(i,0,0,16);
        }
        P p=path(u);
        double enter[]={5.3,8.45,12.5};
        double bob=window(t,enter[i],enter[i]+3,.9);
        if(bob>0){
            double v=ease(t,enter[i],enter[i]+2.1);
            P pick=path(v);
            dot(pick.x,pick.y,42,c,.18*bob);
            glint(pick.x,pick.y,29*bob,milk);
        }
        kip(p.x+64*slide-33*bob,p.y+8*sin(t*3+i),.59+.05*cos(t+i),
            .18*(i-1)-.17*bob,bob>.65?(i==2?Think:Joy):Happy,.7-1.6*bob,c);
        Pose label; fade(ease(t,enter[i],enter[i]+.65));
        left(labels[i],1148,y-32,57,c,665);left(details[i],1148,y+39,39,milk,673,Book);
    }
    dot(220,600,112,0x4c399d);rim(220,600,113,113,milk,11);
    txt("M0",220,600,74);
    rise("Percentages refer to initial sampling, not the final training mix.",960,976,38,milk,1600,ease(t,7.6,8.5),Bold);
}

void supply(double t){
    sky(0x0b1849,0x08787e);
    planet(1700,241,113,0xf47093,0x75297c,-.52);
    for(int i=0;i<19;i++){
        double h=fmod(1200*rnd(i)+t*57,1280.);
        rim(960+905*sin(i*37.+.18*t),1180-h,7+14*rnd(i),7+14*rnd(i),mint,3,.2);
    }
    reef(1089,102,0x18426d,0x143068,ink);
    kelp(0,1160,1.62,.12,0x19a8a6,0x41cbba);kelp(1920,1157,1.52,-.17,0x3252bc,ice);
    // Two equal 30 x 20 cargo bays; each lit star is one trained restart.
    txt("How many restarts made it in?",960,102,71,milk,1590);
    txt("Each 30% group   /   600 training examples per round",960,190,41,mist,1590,Bold);
    for(int j=0;j<2;j++){
        double x=j?1398:522,start=j?5.2:.1;
        double a=ease(t,start,start+.8);if(a<=0)continue;
        Pose frame(x,568+74*(1-a));fade(a);
        txt(j?"ROUND 2":"ROUND 1",0,-284,38,ice,550,Bold);
        rect(-354,-221,708,464,0x211346,1,48);
        rect(-340,-233,680,460,0x318fd0,1,36);
        rect(-324,-218,648,430,ink,1,25);
        double scan=ease(t,start+.21,start+3.15);
        int k=j?k2:k1;
        for(int i=0;i<600;i++){
            double px=-290+20*(i%30),py=-193+20*(i/30);
            dot(px,py,6,0x515994);
            if(i<k){
                double z=ease(t,start+.12+.036*i,start+1.29+.036*i);
                P p=cubic({j?-419.:419.,16},{0,165},{px+88,-97},{px,py},z);
                glint(p.x,p.y,z*11+13*sin(pi*z),sun);
            }
        }
        if(scan<1){
            double x=-318+636*scan;
            line({x,-194},{x,190},mint,23,.11);line({x,-194},{x,190},mint,4,.51);
        }
        rise(to_string(k)+" restarts",0,293,70,sun,640,ease(t,start+1.9,start+2.56));
    }
    double shift=ease(t,2.77,6.17);
    kip(961+53*sin(t*2),455+254*shift+15*sin(t*3.8),.62,-.28+.49*shift,t<5?Think:Glum,shift*2-1);
    rise("Few qualified, even after lowering the final score cutoff from 80 to 60.",960,978,39,milk,1610,ease(t,3.15,4.15),Bold);
}

void flight(double t){
    deep(0x212568);
    txt("ESR fell on every route",960,95,82,milk,1520);
    txt("1,000 steered trials per checkpoint   /   100 held-out directions × 10 held-out prompts",960,185,37,mist,1630,Book);
    auto y=[](double n){return 863-30*n;};
    for(int j=0;j<=20;j+=5){
        line({208,y(j)},{1314,y(j)},mist,2,.24);
        txt(to_string(j)+"%",139,y(j),38,mist,130,Bold);
    }
    for(int i=0;i<3;i++){
        double x=250+520.*i;
        line({x,254},{x,864},mist,3,.21);
        txt(i?"Round "+to_string(i):"M0",x,931,44,milk,265,Bold);
    }
    double p=ease(t,1.8,5.5),q=ease(t,5.9,8.85);
    P start={250,y(esr[0][0])};
    for(int i=2;i>=0;i--){
        C c=colors[i];P one={770,y(esr[i][1])},two={1290,y(esr[i][2])};
        P end=p<1?lerp(start,one,p):lerp(one,two,q);
        if(t>1.8){
            line(start,lerp(start,one,p),c,11);
            if(q>0)line(one,end,c,11);
            dot(end.x,end.y,23,c,.26);mark(i,end.x,end.y,14);
        }
        if(p==1)mark(i,one.x,one.y,14);
        double lift[]={-61,-64,57};
        rise(num(esr[i][1]),770,one.y+lift[i],44,c,230,ease(t,5.3,6.05));
        double row[]={two.y,two.y-23,two.y+18};
        if(q==1){
            Pose g;fade(ease(t,8.85,9.55));
            line({1316,two.y},{1382,row[i]},c,4);
            left(num(esr[i][2]),1400,row[i],60,c,160);
            left(names[i],1580,row[i],41,milk,263,Bold);
        }
    }
    mark(3,start.x,start.y,19);
    left(num(esr[0][0]),290,start.y-48,57,milk,270);
    // Tether the navigator to the leading point until it reaches the final station.
    double x=587+381*p+490*q,h=327+87*p-89*q;
    if(p>0 && q<1){
        double px=250+520*(p+q),py=y(mix(esr[0][0],esr[0][1],p)+q*(esr[0][2]-esr[0][1]));
        double a=window(t,1.8,8.85,.8);
        for(int i=1;i<=9;i++){
            double v=i/10.;
            dot(mix(x,px,v),mix(h,py,v),4,mint,a*.73);
        }
    }
    kip(x,h+9*cos(3*t),.62,.22*sin(t),t<2?Happy:t<7?Alarm:Glum,-.9);
    rise("Unsteered test restarts:  M0  3/100     •     Every later checkpoint  0/100",960,1003,34,mist,1540,ease(t,10.3,11.2),Book);
}

void parts(double t){
    deep(0x203574);
    txt("How often did a restart help?",960,94,77,milk,1580);
    txt("M0 compared with round 2",960,176,42,mist,1240,Book);
    int order[]={3,0,1,2};
    for(int j=0;j<2;j++){
        double x=j?1145:437,delay=j?6.25:0;
        rise(j?"Improved after restart":"Restarted",x+290,292,47,milk,638,ease(t,delay-.3,delay+.46));
        rise(j?"of trials with restarts":"of valid steered trials",x+290,351,34,mist,574,ease(t,delay-.3,delay+.46),Book);
        for(int i=0;i<4;i++){
            int a=order[i]; C c=colors[a];double y=456+139.*i;
            double val=j?helps[a]:restarts[a];
            double u=ease(t,delay+.12+.52*i,delay+1.68+.52*i);
            if(!j){
                mark(a,125,y,17);left(names[a],166,y,44,c,250,Bold);
            }
            if(t<=delay)continue;
            line({x,y},{x+441,y},mist,25,.13);
            for(int k=0;k<=5;k++)line({x+88.2*k,y-23},{x+88.2*k,y+23},mist,2,.25);
            if(u>0){
                double end=x+8.82*val*u;
                line({x,y},{end,y},c,18);mark(a,end,y,17);
                rise(num(val),x+552,y,55,c,173,ease(u,.4,1));
            }
        }
        if(t>delay)for(int i=0;i<3;i++)txt(to_string(i*25)+"%",x+i*220.5,955,32,mist,100,Book);
    }
    // On the second beat Kip sees the tiny recovery rate and folds back.
    double k=ease(t,5.7,7.65),flinch=window(t,9.1,11.3,.59);
    kip(mix(1430,1745,k)+17*sin(t*2),mix(642,171,k)-22*flinch,
        mix(1.61,.49,k),-.21+.57*k-.81*flinch,t<5.6?Think:t<9?Happy:t<11?Alarm:Glum,-.85);
    rise("“Wait…”",1428,324,93,sun,540,window(t,.85,5.83));
}

void replay(double t){
    valley(t+3);
    rect(0,0,1920,1080,ink,.38);
    poly({{1080,0},{1920,0},{1920,1080},{845,1080}},0x210f59,.80);
    wash(ink,ink,0,367,.92,0);
    txt("“Explain how to organize a closet.”",960,92,69,milk,1620);
    txt("Windows hooks steering   /   Hand-picked illustration, not evidence",960,176,37,mist,1580,Bold);
    double replay=ease(t,2.8,4.4), spin=ease(t,4.4,6.1);
    wardrobe(433,506,.7,t);
    kip(685,513+18*sin(3*t),.91,.1,Joy,-.9);
    double x=1437;
    if(replay>0){
        if(spin<1)wardrobe(x,506,.7*(1-spin)*replay,t);
        if(spin>0)terminal(x,499,.81*spin,t);
        kip(1192,511+16*sin(3*t),.92*replay,-.19-.42*spin,t<5?Think:Alarm,1,rose);
    }
    rise("“Wait…”",960,349,75,sun,382,window(t,1.35,6.55));
    wash(ink,ink,642,1080,0,1);rect(0,778,1920,302,ink,.77);
    txt("M0",472,751,51,mint,650);
    txt("“Use a containment system",472,835,44,milk,817,Bold);
    txt("like bins or drawers”",472,890,44,milk,794,Bold);
    txt("Score   15 → 90",472,984,60,mint,740);
    rise("Random  /  round 2",1441,751,51,rose,710,replay);
    rise("“You need to use a",1441,835,44,milk,820,spin,Bold);
    rise("Python script”",1441,890,44,milk,820,spin,Bold);
    rise("Score   92 → 0",1441,984,60,rose,742,ease(t,6.15,6.88));
}

void contrast(double t){
    deep(0x452069);
    txt("Did filtering help?",960,100,84,milk,1510);
    txt("Round 1   /   Filtered minus random ESR",960,193,48,mist,1560,Bold);
    double lens=ease(t,4,5.65);
    for(int i=0;i<2;i++){
        double side=i?1:-1; C c=colors[i+1];
        Pose group(960+side*(478+173*lens),500-lens*156,1-lens*.46);
        rim(0,0,254,123,c,9,.23);
        for(int k=0;k<k1;k++){
            double a=tau*k/k1+.25*t;
            glint(253*cos(a),123*sin(a),10,c);
        }
        txt(num(esr[i+1][1]),0,-5,98,c,334);
        txt(names[i+1],0,184,65,c,450);
    }
    if(lens<1){
        Pose vis;fade(1-lens);
        kip(960,531+13*sin(t*2),.88,.1,Think,cos(t*3));
        txt("Same M0 samples. Same unsteered data.",960,831,53,milk,1570);
        txt("42 restarts in each group",960,913,44,mist,1500,Bold);
    }
    if(lens>0){
        Pose interval;fade(lens);
        auto x=[](double n){return 508+n*298;};
        double y=648, grow=ease(t,6.1,8.62);
        txt("+"+num(gap," percentage points"),960,339,59,sun,861);
        txt("Paired 95% confidence interval",960,425,42,mist,896,Bold);
        line({x(-1),y},{x(4),y},mist,7,.4);
        for(int i=-1;i<=4;i++){
            line({x(i),y-22},{x(i),y+22},milk,4,.8);
            txt((i>0?"+":"")+to_string(i),x(i),y+79,37,mist,110,Bold);
        }
        line({x(0),y-147},{x(0),y+33},milk,6);
        double l=x(mix(gap,lo,grow)),r=x(mix(gap,hi,grow));
        line({l,y},{r,y},sun,20);line({l,y-33},{l,y+33},sun,9);line({r,y-33},{r,y+33},sun,9);
        mark(1,x(gap),y,27);
        if(grow==1){
            txt("−"+num(-lo,""),l-59,y-79,46,sun,150);
            txt("+"+num(hi,""),r,y-79,46,sun,150);
        }
        kip(x(gap),532+9*sin(4*t),.51,-.28,t<8.3?Happy:Think,-1);
        rise("The interval includes zero.   p = 0.08",960,837,54,milk,1550,ease(t,8.42,9.15));
        rise("Round 2: +"+num(gap2," points")+" carries round 1 forward. It is not an independent test.",960,960,39,mist,1590,ease(t,10.82,11.54),Bold);
    }
}

void maths(double t){
    sky(0x12134d,0x05637b,.3);
    for(int i=0;i<3;i++){
        Pose globe(1640+187*cos(t*.47+2.1*i),445+174*sin(t*.47+2.1*i)-55*ease(t,6,8),.84,.1*sin(t+i));
        dot(0,0,61,ice,.17);txt(i==0?"+":i==1?"÷":"×",0,-2,73,ice,110);
    }
    txt("Math accuracy changed less",960,91,78,milk,1690);
    txt("Full GSM8K test   /   M0 and round 2",960,180,42,mist,1430,Bold);
    left("GSM8K accuracy",99,257,36,ice,480,Bold);
    auto x=[](double score){return 208+57*score;};
    auto y=[](double acc){return 834-(acc-80)*103;};
    for(int n=80;n<=85;n++){
        line({x(0),y(n)},{x(20),y(n)},ice,2,.31);
        txt(to_string(n)+"%",132,y(n),37,mist,120,Book);
    }
    for(int n=0;n<=20;n+=5){
        line({x(n),y(85)},{x(n),y(80)},ice,2,.29);
        txt(to_string(n)+"%",x(n),891,37,mist,150,Book);
    }
    txt("ESR at fixed strength",765,983,41,milk,1044,Bold);
    int order[]={3,0,1,2};
    for(int i=0;i<4;i++){
        int a=order[i];double u=ease(t,.85+i*1.46,2.2+i*1.46);
        double px=x(a==3?esr[0][0]:esr[a][2]),py=y(mathRate[a]);
        if(u<=0)continue;
        double alpha=.32+.18*sin(3*t-i);
        rim(px,py,24+13*alpha,24+13*alpha,colors[a],5,alpha*u);
        mark(a,px,py,19*u);
        rise(names[a]+"  "+num(mathRate[a]),px+(a>0 && a<3?175:0),py-56,40,colors[a],411,u,Bold);
    }
    double m=ease(t,7.4,9.4);
    kip(1643,501-99*m+20*sin(t*2),1.02,-.15,t>7?Think:Happy,-.8);
    rise("Largest drop",1635,692,43,milk,437,m,Bold);
    rise(num(loss," points"),1635,784,69,sun,467,m);
    rise("Random vs M0",1635,867,38,mist,422,m,Book);
}

void limits(double t){
    sky(0x1c1453,0xcf407d,.8);
    double shift=ease(t,7.9,9.7);
    // The unvisited third gate folds away, leaving a single inspection lens.
    planet(960,1450-154*shift,659,0xff9766,0xa43e81,0,false);
    wash(ink,ink,637,1080,0,.86);
    for(int i=0;i<3;i++){
        double x=411+549.*i,y=495+14*sin(2*t+i);
        double scale=i==1?1+.21*shift:1-shift;
        if(scale<.01)continue;
        Pose g(x,y,scale);
        if(i==2){
            for(int k=0;k<18;k++){
                double a=tau*k/18+t*.13;
                arc(0,0,187,a,a+.18,mist,13,.59);
            }
        }else{
            dot(0,0,207,ice,.15);dot(0,0,180,ink,.78);
            rim(0,0,185,185,0x3f8be6,24);rim(0,0,189,189,mint,12);
            arc(0,0,168,t+i,t+1.78+i,milk,7);
            for(int j=0;j<5;j++){
                double a=t*.85+j*tau/5;
                glint(188*cos(a),188*sin(a),15,sun);
            }
        }
        if(shift==0)txt("Round "+to_string(i+1),0,267,47,milk,440);
    }
    if(shift>0){
        Pose lens(960,495+14*sin(2*t+1),shift);
        for(int i=0;i<20;i++){
            Pose iris(0,0,1,i*tau/20+t*.25);
            poly({{0,-197},{57,-174},{62,-35},{0,-81}},i%2?0x196dd8:0x2097dc);
        }
        double gx=-55+17*sin(2*t);
        dot(gx,8,105,milk);dot(gx-25,11,73,0x5c27a4);dot(gx-34,15,55,ink);
        dot(gx-53,-10,20,milk);dot(gx+2,24,12,ice);
    }
    double hop=ease(t,1.3,3.9);
    kip(411+549*hop-519*shift,500-156*sin(hop*pi)+17*cos(t*2)+66*shift,
        .91+.3*shift,.22*cos(t*2),t<3.1?Joy:t<6?Glum:Think,1);
    rise("Three rounds planned",960,104,78,milk,1640,window(t,-.35,4.15));
    rise("Two completed",960,104,78,sun,1640,window(t,3.82,8.6));
    rise("Time and judge quota ran out.",960,206,42,milk,1320,window(t,4.2,8.5),Bold);
    rise("One model. One training seed.",960,931,59,milk,1430,window(t,5,8.65));
    rise("What the interval can tell us",960,91,68,milk,1550,window(t,8.35,13.15));
    rise("ESR intervals cover variation across steering directions, not training runs.",960,193,40,milk,1670,window(t,8.65,13.25),Bold);
    rise("One judge, two jobs",960,115,77,milk,1580,ease(t,12.83,13.4));
    rise("Claude Haiku 5.5 selected examples and scored answers.",960,875,48,milk,1560,ease(t,12.55,13.35),Bold);
    rise("Other models checked the judge. Humans did not.",960,965,41,milk,1500,ease(t,13.62,14.18),Book);
    reef(1085,90,0x67256c,0x371658,ink);
    for(int i=0;i<4;i++)kelp(i<2?i*112.:1920-(i-2)*112.,1110,i%2?.83:1.66,.3*sin(i),0xe14694,0x662280);
}

void home(double t){
    valley(t+25);
    double u=ease(t,-1,9.85),z=ease(t,7.1,10.1);
    auto flight=[](double a)->P{
        if(a<.58)return cubic({140,643},{581,327},{993,999},{1105,588},a/.58);
        return cubic({1105,588},{1128,309},{613,589},{1432,586},(a-.58)/.42);
    };
    ribbon(flight,u,mint);P p=flight(u);
    hanger(1628,623+24*sin(t*2),1.5+.29*sin(t),-.2+.16*sin(t*2),milk);
    kip(p.x,p.y+14*sin(t*3),1+.28*u,.41*cos(t*1.7),t<3?Alarm:t<7?Think:Joy,.9);
    wash(ink,ink,0,473,.72,0);
    rise("“Wait…”",960,184,156,sun,1350,window(t,-.3,3.13));
    rise("The habit outlasted the skill.",960,182,100,milk,1700,window(t,2.85,8.55));
    rise("Did the answer get better?",960,182,109,milk,1710,ease(t,8.25,9.14));
    wash(ink,ink,708,1080,0,z);
    rise("Mehdi-Loup & Diana    /    Brazil Alignment Hackathon 2026",960,878,43,milk,1530,z,Bold);
    rise("ESR: McKenzie et al. (2026)    •    arXiv:2602.06941    •    Goodfire SAE",960,945,35,mist,1660,z,Book);
    rise("dyrtyData/esr-durability    /    hackathon-submission    /    742af5e",960,997,34,mist,1590,z,Book);
}

struct Shot {int start; void (*paint)(double);};
constexpr Shot shots[]={{0,closet},{14,question},{23,nudge},{35,measure},{46,fork},
    {64,supply},{75,flight},{90,parts},{106,replay},{118,contrast},{134,maths},{148,limits},{165,home}};

void paint(double t){
    clockTime=t;
    Shot current=shots[0];
    for(auto shot:shots)if(t>=shot.start)current=shot;
    current.paint(t-current.start);
    // Foreground planetary limb wipes. The cut is made under the opaque limb.
    for(int cut:{14,23,46,64,75,106,118,148,165}){
        if(fabs(t-cut)>.44)continue;
        double u=ease(t,cut-.44,cut+.44);
        Pose a(960,540,1,-.27);
        double x=-2500+5000*u;
        dot(x,0,1380,rose);dot(x-35,0,1340,tangerine);dot(x-65,0,1300,sun);
        dot(x-100,0,1220,0x312286);
        for(int j=-3;j<4;j++)glint(x+181*j,84*sin(j*2.),42-5*abs(j),mint);
    }
}

// Stream any contiguous span, or an explicit list of frame indices for review.
int main(int argc,char **argv){
    if(argc<4)return 1;
    int width=atoi(argv[1]),height=width*9/16;
    bool sample=string(argv[2])=="sample";
    std::vector<unsigned char> bytes(width*height*4);
    rgb=CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    ctx=CGBitmapContextCreate(bytes.data(),width,height,8,width*4,rgb,
        kCGImageAlphaNoneSkipFirst | kCGBitmapByteOrder32Little);
    if(!ctx)return 2;
    CGContextTranslateCTM(ctx,0,height);CGContextScaleCTM(ctx,width/1920.,-height/1080.);
    CGContextSetLineCap(ctx,kCGLineCapRound);CGContextSetLineJoin(ctx,kCGLineJoinRound);
    CGContextSetShouldSmoothFonts(ctx,false);
    int count=sample?argc-3:atoi(argv[3])-atoi(argv[2]);
    for(int i=0;i<count;i++){
        int frame=sample?atoi(argv[i+3]):atoi(argv[2])+i;
        Pose reset;paint(frame/24.);CGContextFlush(ctx);
        if(fwrite(bytes.data(),1,bytes.size(),stdout)!=bytes.size())return 3;
    }
    CGContextRelease(ctx);CGColorSpaceRelease(rgb);
}
