#pragma once
#include "ink.hpp"

// Kip, a golden cuttlefish with a sprung signal lantern. The mantle squashes
// while the tips of the swimming skirt and the two fins follow on a delay.
enum Mood{Happy,Alarm,Think,Glum,Joy};
void kip(double x,double y,double s,double angle,Mood mood=Happy,double look=.5,C accent=mint){
    double t=clockTime, flutter=sin(6*t), panic=mood==Alarm, blink=pow(std::max(0.,cos(t*2.11)),160);
    Pose body(x,y,s,angle+.04*sin(t*3));
    double squish=1+.034*flutter-.095*panic;
    CGContextScaleCTM(ctx,squish,1/squish);
    for(int i=-2;i<=2;i++){
        double a=i*26.,d=17*sin(t*6+i*.89)-22, h=134-8*i*i+8*cos(t*5+i);
        curve({a*.9,49},{a+12,89},{a*1.4+d*1.7,h-5},{a*1.46+d,h},0xb73265,25);
        curve({a*.9,49},{a+12,89},{a*1.4+d*1.7,h-5},{a*1.46+d,h-3},i%2?0xff6835:tangerine,19);
        dot(a*1.46+d,h-4,5,sun);
    }
    for(double f:{-1.,1.}){
        Pose fin(f*78,13,1,f*(.25*flutter-.35*panic));
        CGContextScaleCTM(ctx,f,1);
        poly({{0,-40},{65,-72},{62,-16},{36,24},{8,40}},0xff525c);
        poly({{0,13},{54,-52},{36,11},{6,44}},0xc63370);
        poly({{0,-38},{65,-72},{17,-18}},sun);
    }
    P tip={-53+13*sin(t*3)-38*panic,-132+6*cos(t*4)};
    curve({0,-70},{20,-108},{tip.x+32,tip.y-14},tip,tangerine,10);
    C lamp=panic?rose:accent;
    dot(tip.x,tip.y,32,lamp,.16); dot(tip.x,tip.y,20,lamp);glint(tip.x,tip.y,16,milk);
    oval(0,8,103,91,0xaf2a67);oval(0,0,106,92,0xff6735);oval(0,-9,102,87,0xffa52c);
    oval(0,-20,96,76,sun);oval(-19,-49,62,31,0xffed88);
    oval(-50,-69,15,6,milk);dot(-25,-76,5,milk);
    double dx=look*12;
    oval(dx,9,87,65,0xff8f17); oval(dx,4,87,64,0x302064);oval(dx,12,85,56,ink);
    for(double f:{-1.,1.}){
        Pose eye(dx+f*35,3-3*panic);
        double h=std::max(.06,1-blink);
        if(mood==Joy){curve({-16,3},{-11,-18},{11,-18},{16,3},milk,8);}
        else if(h<.17){line({-13,0},{13,0},milk,6);}
        else{
            Pose lid;
            CGContextScaleCTM(ctx,1,h);
            oval(0,0,21+3*panic,27+4*panic,milk);
            oval(look*7,1,12-4*panic,18-6*panic,0x433095);
            oval(look*7,-1,10-4*panic,15-6*panic,ink);
            dot(look*7-4,-7,4,milk);dot(look*7+4,6,2,ice);
        }
        oval(f*19,28,11,5,0xff6385);
        if(mood==Glum||mood==Think)line({-f*9,-34},{f*9,-29.-11*(mood==Think && f<0)},milk,5);
    }
    if(mood==Alarm) oval(dx,32,9,12,rose);
    else if(mood==Glum)curve({dx-12,42},{dx-6,30},{dx+6,30},{dx+12,42},milk,5);
    else if(mood==Think)line({dx-5,36},{dx+8,35},milk,5);
    else curve({dx-14,31},{dx-10,46},{dx+10,46},{dx+14,31},milk,6);
    if(mood==Joy || panic)for(int i=-1;i<=1;i++){
        Pose spark(110,-78,1,.57*i+.6); line({0,-13},{0,-35-5*flutter},lamp,8);
    }
    curve({-61,68},{-38,93},{35,91},{64,67},0x225779,19);
    curve({-61,63},{-38,88},{35,86},{64,62},accent,15);
    glint(2,84,16,milk);
}

void sky(C zenith,C horizon,double speed=1){
    wash(zenith,horizon);
    for(int i=0;i<160;i++){
        double z=rnd(i+30),x=fmod(rnd(i)*1990+8000-clockTime*(2+17*z)*speed,1990)-35;
        double y=rnd(201+i)*1080,k=.62+.35*sin(clockTime*2+i*7.4);
        if(i%15==0)glint(x,y,6+7*k,i%3?ice:milk);
        else dot(x,y,1.1+2.5*z,i%3?milk:ice,k*.57);
    }
}
void planet(double x,double y,double r,C a,C b,double angle,bool rings=true){
    Pose planet(x,y,r/100,angle);
    dot(0,0,112,a,.11);dot(0,0,102,a,.35);
    if(rings)rim(0,0,170,28,b,9);
    {
        Pose disc;CGContextBeginPath(ctx);CGContextAddEllipseInRect(ctx,CGRectMake(-100,-100,200,200));CGContextClip(ctx);
        wash(a,b,-100,100);
        for(int i=0;i<13;i++){
            double dx=fmod(rnd(i)*300+clockTime*4,300.)-150;
            rect(dx-45,i*15.-99,rnd(48+i)*140+30,5+rnd(i)*10,i%2?milk:b,.21,9);
        }
        oval(41,59,115,91,ink,.18);
    }
    if(rings){
        auto orbit=[](double u)->P{return {170*cos(u),28*sin(u)};};
        trace(orbit,0,pi,milk,8,.87); trace(orbit,0,pi,a,3);
        dot(-137,32,9,a);dot(154,-30,6,milk);
    }
}
void kelp(double x,double y,double s,double turn,C a,C b){
    Pose plant(x,y,s,turn+.055*sin(clockTime*1.7+x));
    line({0,0},{0,-185},b,9);
    for(int i=0;i<4;i++)for(double side:{1.,-1.}){
        Pose leaf(0,-22-i*42,1,side*(.98-i*.11));
        oval(0,-44,22-i*2,52-i*4,i%2?b:a);line({0,-4},{0,-53},ink,4,.35);
    }
    oval(0,-199,17,42,a);dot(0,-245,10,sun);
}
void reef(double y,double h,C far,C mid,C near){
    C shade[]={far,mid,near};
    for(int j=0;j<3;j++){
        double step=235.-40*j, scroll=fmod(clockTime*(10+j*18),step*16);
        for(int i=-1;i<32;i++){
            double x=i*step-scroll, p=y+h*(.48*j-.82*rnd(i%16+50*j));
            if(x>1920+step || x<-step)continue;
            poly({{x-step,1120},{x-step,p+h},{x-.29*step,p+.18*h},{x+.18*step,p},
                  {x+step,p+.64*h},{x+step,1120}},shade[j]);
            poly({{x+.18*step,p},{x+.7*step,p+.4*h},{x+.55*step,p+1.3*h}},ink,.21);
        }
    }
}
void valley(double t){
    sky(0x191057,0x8a40db);
    wash(0xe83bc2,0xff7753,480,1080,0,1);
    double sy=641+26*cos(t*.34);
    dot(1500,sy,379,sun,.11);dot(1500,sy,307,sun,.21);dot(1500,sy,270,sun);
    planet(1840-1.8*t,101+9*sin(t),46,ice,0x4440b8,-.3);
    for(int i=0;i<22;i++){
        double x=fmod(2000*rnd(i)+t*19,2240.)-220;
        rect(x,625+200*rnd(i+35),100+200*rnd(i+86),7+16*rnd(i+58),i%2?milk:rose,.35,20);
    }
    reef(850,226,0xa13eae,0x5c2596,0x201563);
    for(int i=0;i<9;i++)kelp(i*253.,1206,.69+rnd(i+18)*.63,.4*sin(i),0x104779,0x099ea5);
    reef(1050,110,0x271758,ink,0x0b0d35);
    kelp(1882,1120,1.58,-.31,0x205db2,0x19b9b2);kelp(18,1139,1.25,.31,0x5140c3,0xde4b9c);
}
// At chart depth the bright foreground is confined to the outer margins.
void deep(C tone=0x382180){
    sky(0x0c103b,tone,.36);
    planet(1960,13+18*sin(clockTime*.45),172,0xc648bd,0x462498,-.62);
    planet(-82,978,148,0x165eb4,0x221566,-.25,false);
    reef(1080,77,0x282069,0x171749,0x0e1039);
    kelp(1915,1146,.94,-.27,0x0e658b,0x239db0);
    kelp(15,1132,.83,.19,0x4440ad,0xa139a3);
}
void hanger(double x,double y,double s,double a,C c){
    Pose p(x,y,s,a);
    arc(0,-48,20,-pi,.5*pi,c,10);line({0,-28},{0,-10},c,10);
    for(double f:{1.,-1.})line({0,-10},{f*75,36},c,10);
    line({-75,36},{75,36},c,10);
}
void wardrobe(double x,double y,double s,double t){
    Pose w(x,y,s,.028*sin(t));
    for(double f:{-1.,1.})rect(203*f-22,250,44,67,0xf74873,1,12);
    rect(-274,-292,548,590,0x992e77,1,52);rect(-274,-308,548,590,0xfa4864,1,52);
    rect(-270,-307,540,571,0xff9252,1,48);rect(-245,-274,490,506,0x501668,1,19);
    rect(-230,-241,460,461,0x8436a0,1,15);
    rect(-246,-190,492,15,sun,1,8);
    for(int i=0;i<3;i++){
        Pose shirt(i*145-145,-181,1,.09*sin(t*2+i));
        C c=colors[i]; hanger(0,61,1,0,milk);
        poly({{-37,65},{0,84},{37,65},{98,105},{71,145},{57,136},{57,252},
              {-57,252},{-57,136},{-71,145},{-98,105}},c);
        poly({{-58,131},{-58,252},{54,252},{-28,225}},ink,.19);
        glint(0,160,33,milk);
    }
    rect(-250,90,500,16,tangerine);
    for(int i=0;i<2;i++){
        Pose bin(i*219-110,172+12*sin(t*2+i));
        rect(-98,-44,196,100,0x41379a,1,14);rect(-98,-44,196,85,0x4663e1,1,12);
        rect(-101,-53,202,19,ice,1,7);rect(-26,-19,52,19,ink,1,10);
    }
    glint(-254,-273,38,milk);glint(257,232,20,sun);
}
void cursor(double x,double y,double s,double angle){
    Pose arrow(x,y,s,angle);
    poly({{-44,-86},{63,12},{24,19},{54,71},{12,91},{-13,38},{-44,70}},milk);
    poly({{-29,-52},{31,3},{3,8},{34,64},{20,70},{-10,14},{-29,35}},0x4a37bd);
}
void terminal(double x,double y,double s,double t){
    Pose p(x,y,s,.07*sin(t));
    rect(-76,146,152,113,0x754dd2);rect(-158,237,316,25,ice,1,10);
    rect(-282,-202,564,408,0x5e32ad,1,45);rect(-282,-217,564,399,ice,1,40);
    rect(-259,-191,518,329,ink,1,19);
    for(int i=0;i<7;i++){
        double start=-225+34*(i%3),w=155+93*sin(i+1);
        rect(start,-145+40.*i,w,16,colors[i%3],.95,7);
        rect(start+w+20,-145+40.*i,70,16,mist,.6,7);
    }
    cursor(93+85*cos(t*2),26+80*sin(t*3),1.7,-.26);
}
template<class F> void ribbon(F f,double u,C c){
    double v=std::max(0.,u-.55);
    trace(f,0,u,c,6,.4);trace(f,v,u,c,21,.22);trace(f,v,u,c,9);
    for(int i=0;i<28;i++){
        double z=i/28.;if(z*.5>u)break;
        P p=f(u-z*.5);glint(p.x+sin(i*27.)*z*40,p.y+sin(i*56.)*z*47,10-7*z,i%2?milk:c);
    }
}
